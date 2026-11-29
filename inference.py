"""Run one model on NPZ tiles or paired maturity crops; not a WSI pipeline."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.runtime import load_config, image_tensor, make_model, load_checkpoint
from src.ops import apply_tls_cascade


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    p.add_argument('--task', choices=['tls','tumor_bed','maturity'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='output NPZ file')
    p.add_argument('--device', default='cpu')
    p.add_argument('--variant', choices=['research','compact'], default='research')
    p.add_argument('--allow-legacy-checkpoint', action='store_true', help='acknowledge that checkpoint preprocessing must be independently verified')
    args=p.parse_args()
    config=load_config(args.config)
    if args.task=='tls' and config['tls']['tta'] != ['identity','horizontal_flip','vertical_flip']:
        raise ValueError('TLS entry point supports identity, horizontal_flip, vertical_flip TTA only')
    data=np.load(args.data, allow_pickle=False)
    key='local' if args.task=='maturity' else 'image'
    x=image_tensor(data[key],config)
    expected=config['input']['maturity_crop_size'] if args.task=='maturity' else config['input']['tile_size']
    if tuple(x.shape[-2:]) != (expected,expected): raise ValueError(f'input must be {expected}x{expected}')
    if args.task=='maturity':
        context=image_tensor(data['context'],config)
        if context.shape != x.shape: raise ValueError('local and context shapes must match')
    model=make_model(args.task,args.variant)
    ckpt=load_checkpoint(model,args.checkpoint,args.task,args.variant)
    if 'preprocessing' not in ckpt and not args.allow_legacy_checkpoint:
        raise ValueError('legacy checkpoint lacks preprocessing metadata; verify configuration and pass --allow-legacy-checkpoint')
    if 'preprocessing' in ckpt and ckpt['preprocessing'] != config['preprocessing']:
        raise ValueError('checkpoint preprocessing differs from config')
    model.to(args.device).eval()
    outputs=[]
    with torch.inference_mode():
        for i in range(len(x)):
            tile=x[i:i+1].to(args.device)
            if args.task=='maturity':
                out=model(tile,context[i:i+1].to(args.device))
                prob=torch.softmax(out['class_logits'],dim=1)[0].cpu().numpy()
                outputs.append({'class_probabilities':prob,'prediction':int(prob.argmax()),'ordinal_logits':out['ordinal_logits'][0].cpu().numpy()})
            elif args.task=='tumor_bed':
                out=model(tile)
                prob=torch.sigmoid(F.interpolate(out['semantic_logits'],size=(expected,expected),mode='bilinear',align_corners=False))[0,0].cpu().numpy()
                outputs.append({'semantic_probability':prob,'semantic_mask':prob >= config['tumor_bed']['semantic_threshold']})
            else:
                probs=[]; objs=[]
                for dims in [(),(-1,),(-2,)]:
                    inp=torch.flip(tile,dims) if dims else tile
                    out=model(inp)
                    logits=F.interpolate(out['mask_logits'],size=(expected,expected),mode='bilinear',align_corners=False)
                    prob=torch.sigmoid(logits)
                    if dims: prob=torch.flip(prob,dims)
                    probs.append(prob[0,0].cpu().numpy()); objs.append(float(torch.sigmoid(out['objectness_logits']).mean().cpu()))
                result=apply_tls_cascade(np.array([probs]),objs,base_threshold=config['tls']['base_threshold'],uncertainty_weight=config['tls']['uncertainty_weight'],objectness_gate=config['tls']['objectness_gate'],min_component_area_px=config['tls']['min_component_area_px'])
                outputs.append({'mask_probability':result['mean_probability'],'binary_mask':result['binary_mask'],'objectness':result['objectness'],'component_count':result['component_count']})
    if not outputs: raise ValueError('empty input dataset')
    if args.out.suffix.lower() != '.npz': raise ValueError('--out must end in .npz')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**{k:np.asarray([o[k] for o in outputs]) for k in outputs[0]})
    print(json.dumps({'task':args.task,'samples':len(outputs),'output':str(args.out),'checkpoint_has_preprocessing': 'preprocessing' in ckpt, 'warning':'Legacy checkpoints do not declare preprocessing; supply the verified training preprocessing.' if 'preprocessing' not in ckpt else None}))

if __name__=='__main__': main()

