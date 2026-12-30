import numpy as np
_verified=None
def infer(model,image,device,score_threshold,mask_threshold,torch):
    global _verified
    from torchvision.models.detection import roi_heads as roi
    a=np.array(image);tensor=torch.from_numpy(a).permute(2,0,1).float().div_(255).to(device)
    with torch.inference_mode():
        result=model([tensor])[0];keep=(result['scores']>=score_threshold)&(result['labels']==1)
        masks=result['masks'][keep].float().cpu();boxes=result['boxes'][keep].float().cpu();scores=result['scores'][keep].float().cpu().tolist()
    del tensor,result
    instances=[];W,H=image.size
    if not scores:return []
    # Keep torchvision's integer expansion and interpolation. Translate only after rounding.
    if _verified is not False:
        try:
            padded,scale=roi.expand_masks(masks,1)
            expanded=roi.expand_boxes(boxes,scale).to(dtype=torch.int64)
            def local(i):
                b=expanded[i]
                x,y,u,v=b.tolist()
                if u<0 or v<0 or x>=W or y>=H:return None
                left=max(x,0);top=max(y,0)
                bb=b-b.new_tensor([left,top,left,top])
                patch=roi.paste_mask_in_image(padded[i,0],bb,min(H,v+1)-top,min(W,u+1)-left)
                return trim(patch,left,top)
            if _verified is None:
                for j in range(min(12,len(scores))):
                    fast=local(j)
                    slow=trim(roi.paste_masks_in_image(masks[j:j+1],boxes[j:j+1],(H,W))[0,0],0,0)
                    if (fast is None)!=(slow is None) or (fast is not None and (fast[0]!=slow[0] or not np.array_equal(fast[1],slow[1]))):
                        raise ValueError('Mask mismatch')
                _verified=True
                print('Local mask paste verified',flush=True)
        except Exception as exc:
            print('Using full mask paste',exc,flush=True);_verified=False
    for i,score in enumerate(scores):
        if _verified:
            out=local(i)
        else:
            out=trim(roi.paste_masks_in_image(masks[i:i+1],boxes[i:i+1],(H,W))[0,0],0,0)
        if out is not None:instances.append((i+1,float(score),*out))
    return instances
def trim(patch,left,top):
    mask=patch.numpy()>=.5
    y,x=np.nonzero(mask)
    if not x.size:return None
    a,b,c,d=int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1
    return (a+left,b+top,c+left,d+top),mask[b:d,a:c].copy()
