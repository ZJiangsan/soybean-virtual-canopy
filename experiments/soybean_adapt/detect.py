import numpy as np
def infer(model,image,device,score_threshold,mask_threshold,torch):
    from torchvision.models.detection.roi_heads import paste_masks_in_image
    a=np.array(image);tensor=torch.from_numpy(a).permute(2,0,1).float().div_(255).to(device)
    with torch.inference_mode():
        result=model([tensor])[0];keep=(result['scores']>=score_threshold)&(result['labels']==1)
        masks=result['masks'][keep].float().cpu();boxes=result['boxes'][keep].float().cpu();scores=result['scores'][keep].float().cpu().tolist()
    del tensor,result
    instances=[];W,H=image.size
    for i,score in enumerate(scores):
        full=paste_masks_in_image(masks[i:i+1],boxes[i:i+1],(H,W))[0,0]>=mask_threshold
        y,x=torch.where(full)
        if not x.numel():continue
        box=(int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1);x0,y0,x1,y1=box
        instances.append((float(score),box,full[y0:y1,x0:x1].numpy().copy()))
    return sorted(instances,key=lambda e:e[0],reverse=True)

