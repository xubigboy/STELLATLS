"""Research WSI pipeline; outputs require validation against study annotations."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import cv2
import numpy as np
import openslide
from PIL import Image, ImageFilter
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F
from src.runtime import load_config, image_tensor, make_model, load_checkpoint
from src.ops import apply_tls_cascade
from src.spatial import assign_spatial_compartment
from src.clinical_features import calculate_features, locked_ai_tls_score


def tissue_mask(rgb, saturation_min, value_max):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]>=saturation_min)&(hsv[:,:,2]<=value_max)).astype(np.uint8)
    kernel=np.ones((5,5),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    count, labels, stats, _=cv2.connectedComponentsWithStats(mask,8)
    min_area=max(64, int(math.ceil(mask.size*0.0005)))
    keep=np.zeros(count,dtype=bool)
    keep[1:]=stats[1:,cv2.CC_STAT_AREA]>=min_area
    return keep[labels]


def spatial_maps(tissue, tumor, coverage, pixel_um):
    if not np.isfinite(pixel_um) or pixel_um <= 0: raise ValueError('MPP must be positive')
    if tissue.shape != tumor.shape or tumor.shape != coverage.shape: raise ValueError('map shapes differ')
    if not tissue.any(): return None, {}, 'no_evaluable_tissue'
    if np.any(tissue & ~coverage): return None, {}, 'unprocessed_tissue'
    # A tumor touching the analysis edge may extend into an unprocessed field.
    exposed=ndi.binary_dilation(tumor,structure=np.ones((3,3))) & ~coverage
    if exposed.any(): return None, {}, 'tumor_boundary_touches_unprocessed_area'
    if not tumor.any() or tumor.all(): return None, {}, 'empty_or_full_tumor_mask'
    if tumor[0,:].any() or tumor[-1,:].any() or tumor[:,0].any() or tumor[:,-1].any(): return None, {}, 'tumor_boundary_touches_slide_edge'
    # Distance is measured to the rasterized boundary, not to the other region's center.
    boundary=tumor & ~ndi.binary_erosion(tumor,structure=np.ones((3,3)),border_value=0)
    if not boundary.any(): return None, {}, 'invalid_tumor_boundary'
    dist=ndi.distance_transform_edt(~boundary,sampling=pixel_um).astype(np.float32)
    dist[~tumor]*=-1
    pixel_area=(pixel_um/1000)**2
    areas={'intratumoral':float(np.count_nonzero(tissue & (dist>500))*pixel_area),
           'invasive_margin':float(np.count_nonzero(tissue & (np.abs(dist)<=500))*pixel_area),
           'peritumoral':float(np.count_nonzero(tissue & (dist < -500))*pixel_area)}
    return dist,areas,None


def finite_json(value):
    if isinstance(value,dict): return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [finite_json(v) for v in value]
    if isinstance(value,(np.floating,float)): return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer): return int(value)
    if isinstance(value,np.bool_): return bool(value)
    return value


def read_scaled(slide,x,y,w,h,scale):
    level=slide.get_best_level_for_downsample(scale)
    ds=slide.level_downsamples[level]
    region=slide.read_region((int(x),int(y)),level,(math.ceil(w*scale/ds),math.ceil(h*scale/ds))).convert('RGB')
    return region.resize((w,h),Image.Resampling.BILINEAR)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slide',type=Path,required=True);p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    for name in ('tls','tumor','maturity'): p.add_argument('--'+name+'-checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--allow-legacy-checkpoint',action='store_true');p.add_argument('--mpp',type=float)
    p.add_argument('--blur-radius',type=float,required=True,help='Gaussian radius in crop pixels; verify against the checkpoint')
    p.add_argument('--tissue-saturation-min',type=int,required=True);p.add_argument('--tissue-value-max',type=int,required=True)
    p.add_argument('--max-tiles',type=int,help='smoke test only; does not produce valid slide-level estimates')
    p.add_argument('--score-parameters',type=Path,help='JSON with frozen e_mean, e_sd, sfl_mean, sfl_sd, raw_mean, raw_sd')
    args=p.parse_args();cfg=load_config(args.config)
    if not (0<=args.tissue_saturation_min<=255 and 0<=args.tissue_value_max<=255 and args.blur_radius>=0): raise ValueError('invalid tissue thresholds or blur radius')
    if args.max_tiles is not None and args.max_tiles<1: raise ValueError('--max-tiles must be positive')
    if cfg['tls']['tta'] != ['identity','horizontal_flip','vertical_flip']: raise ValueError('unsupported TLS TTA')
    models={}
    for task,path in [('tls',args.tls_checkpoint),('tumor_bed',args.tumor_checkpoint),('maturity',args.maturity_checkpoint)]:
        model=make_model(task,'research'); ck=load_checkpoint(model,path,task,'research')
        if 'preprocessing' not in ck and not args.allow_legacy_checkpoint: raise ValueError(f'{task}: legacy checkpoint lacks preprocessing metadata')
        if 'preprocessing' in ck and ck['preprocessing']!=cfg['preprocessing']: raise ValueError(f'{task}: preprocessing mismatch')
        models[task]=model.to(args.device).eval()
    slide=openslide.OpenSlide(str(args.slide)); W,H=slide.dimensions
    scale=float(cfg['input']['wsi_scale']); size=int(cfg['input']['tile_size']); mw=math.ceil(W/scale);mh=math.ceil(H/scale)
    if scale<=0 or size<=0 or mw*mh>100_000_000: raise ValueError('invalid size or analysis grid exceeds 100 million pixels')
    mx=args.mpp if args.mpp is not None else slide.properties.get('openslide.mpp-x')
    my=args.mpp if args.mpp is not None else slide.properties.get('openslide.mpp-y')
    if mx is None or my is None: raise ValueError('missing MPP metadata; provide --mpp only if known')
    mx,my=float(mx),float(my)
    if mx<=0 or my<=0 or not math.isclose(mx,my,rel_tol=.01): raise ValueError('MPP must be positive and approximately isotropic')
    thumb=slide.get_thumbnail((mw,mh)).convert('RGB').resize((mw,mh),Image.Resampling.BILINEAR)
    tissue=tissue_mask(np.asarray(thumb),args.tissue_saturation_min,args.tissue_value_max)
    tumor_prob=np.zeros((mh,mw),np.float32);tls_mask=np.zeros((mh,mw),bool);coverage=np.zeros((mh,mw),bool)
    tiles=[]
    for y in range(0,mh,size):
        for x in range(0,mw,size):
            h=min(size,mh-y);w=min(size,mw-x)
            if tissue[y:y+h,x:x+w].mean() >= .5: tiles.append((x,y,w,h))
    selected=tiles if args.max_tiles is None else tiles[:args.max_tiles]
    with torch.inference_mode():
        for i,(x,y,w,h) in enumerate(selected):
            patch=read_scaled(slide,round(x*scale),round(y*scale),size,size,scale)
            tile=image_tensor(np.asarray(patch)[None],cfg).to(args.device)
            t=models['tumor_bed'](tile)
            tp=torch.sigmoid(F.interpolate(t['semantic_logits'],size=(size,size),mode='bilinear',align_corners=False))[0,0].cpu().numpy()
            probs=[];objs=[]
            for dims in [(),(-1,),(-2,)]:
                pred=models['tls'](torch.flip(tile,dims) if dims else tile)
                v=torch.sigmoid(F.interpolate(pred['mask_logits'],size=(size,size),mode='bilinear',align_corners=False))
                if dims: v=torch.flip(v,dims)
                probs.append(v[0,0].cpu().numpy());objs.append(float(torch.sigmoid(pred['objectness_logits']).mean().cpu()))
            res=apply_tls_cascade(np.array([probs]),objs,base_threshold=cfg['tls']['base_threshold'],uncertainty_weight=cfg['tls']['uncertainty_weight'],objectness_gate=cfg['tls']['objectness_gate'],min_component_area_px=cfg['tls']['min_component_area_px'])
            tumor_prob[y:y+h,x:x+w]=tp[:h,:w];tls_mask[y:y+h,x:x+w]=res['binary_mask'][:h,:w];coverage[y:y+h,x:x+w]=True
            if (i+1)%25==0: print(f'processed {i+1}/{len(selected)}',flush=True)
    tumor=(tumor_prob>=cfg['tumor_bed']['semantic_threshold']) & coverage
    dist,areas,reason=spatial_maps(tissue,tumor,coverage,mx*scale)
    if args.max_tiles is not None: reason='partial_run';dist=None;areas={}
    labels,n=ndi.label(tls_mask,structure=np.ones((3,3),dtype=bool));objects=ndi.find_objects(labels)
    nodes=[];names=cfg['maturity']['classes'];crop_size=int(cfg['input']['maturity_crop_size']);margin=float(cfg['maturity']['crop_context_margin_fraction'])
    with torch.inference_mode():
        for label,box in enumerate(objects,1):
            if box is None: continue
            yy,xx=box; sub=labels[box]==label; ys,xs=np.nonzero(sub); area=int(sub.sum())
            if area<int(cfg['tls']['min_component_area_px']): continue
            cy=float(yy.start+ys.mean());cx=float(xx.start+xs.mean())
            px=int(round(cx));py=int(round(cy));d=float(dist[py,px]) if dist is not None else float('nan')
            x0=max(0,math.floor((xx.start-margin*(xx.stop-xx.start))*scale));x1=min(W,math.ceil((xx.stop+margin*(xx.stop-xx.start))*scale))
            y0=max(0,math.floor((yy.start-margin*(yy.stop-yy.start))*scale));y1=min(H,math.ceil((yy.stop+margin*(yy.stop-yy.start))*scale))
            if x1<=x0 or y1<=y0: continue
            level=slide.get_best_level_for_downsample(scale); ds=slide.level_downsamples[level]
            crop=slide.read_region((x0,y0),level,(math.ceil((x1-x0)/ds),math.ceil((y1-y0)/ds))).convert('RGB')
            blur=crop.filter(ImageFilter.GaussianBlur(radius=args.blur_radius))
            local=crop.resize((crop_size,crop_size),Image.Resampling.BILINEAR);context=blur.resize((crop_size,crop_size),Image.Resampling.BILINEAR)
            l=image_tensor(np.asarray(local)[None],cfg).to(args.device);c=image_tensor(np.asarray(context)[None],cfg).to(args.device)
            out=models['maturity'](l,c);prob=torch.softmax(out['class_logits'],dim=1)[0].cpu().numpy();pred=int(prob.argmax())
            nodes.append({'x_wsi':cx*scale,'y_wsi':cy*scale,'x_um':cx*scale*mx,'y_um':cy*scale*my,'area_mm2':area*mx*my*scale*scale/1e6,'maturity':names[pred],'maturity_probabilities':prob.tolist(),'signed_distance_um':d,'compartment':assign_spatial_compartment(d),'spatial_evaluable':reason is None,'unknown_reason':reason})
    slide.close();tissue_area=float(tissue.sum()*scale*scale*mx*my/1e6)
    features=calculate_features(nodes,tissue_area,areas,spatial_evaluable=reason is None)
    score=None
    if args.score_parameters and args.max_tiles is None and not np.any(tissue & ~coverage):
        params=json.loads(args.score_parameters.read_text(encoding='utf-8'));score=locked_ai_tls_score(features['e_tls_ratio'],features['sfl_tls_ratio'],**params)
    result={'status':'research_only_not_validated','slide_dimensions':[W,H],'analysis_downsample':scale,'mpp_x':mx,'mpp_y':my,'tissue_area_mm2':tissue_area,'eligible_tiles':len(tiles),'processed_tiles':len(selected),'analyzed_tissue_fraction':float((coverage&tissue).sum()/max(tissue.sum(),1)),'spatial_evaluable':reason is None,'unknown_reason':reason,'compartment_area_mm2':areas,'features':features,'ai_tls_score':score,'nodes':nodes,'preprocessing':cfg['preprocessing'],'tissue_saturation_min':args.tissue_saturation_min,'tissue_value_max':args.tissue_value_max,'blur_radius':args.blur_radius,'limitations':['experimental tissue thresholds','rasterized boundary and connected-component instances','not validated against study outputs']}
    if args.max_tiles is not None or np.any(tissue & ~coverage):
        result['features']=None
        result['ai_tls_score']=None
        result['feature_status']='incomplete_tissue_coverage'
    if args.max_tiles is not None: result['tissue_area_mm2']=None
    args.output_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output_dir/'maps.npz',tissue=tissue,coverage=coverage,tumor_mask=tumor,tls_mask=tls_mask)
    (args.output_dir/'summary.json').write_text(json.dumps(finite_json(result),indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'processed_tiles':len(selected),'tls_instances':len(nodes),'spatial_evaluable':reason is None,'unknown_reason':reason}))

if __name__=='__main__': main()

