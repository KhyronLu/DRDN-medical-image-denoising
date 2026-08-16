import argparse

import torch
import torch.backends.cudnn as cudnn
import numpy as np
import PIL.Image as pil_image
import matplotlib.pyplot as plt
import cv2
import os

import glob
import skimage
import time

from models_denoise import RDN
from utils import convert_rgb_to_y, denormalize, calc_psnr


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-file', type=str,default='../weight/epoch_89.pth')
   # parser.add_argument('--lr-file', type=str, default='path/to/train_lr')
    parser.add_argument('--image-file', type=str,default='./test_orgi.jpg')
    parser.add_argument('--num-features', type=int, default=64)
    parser.add_argument('--growth-rate', type=int, default=64)
    parser.add_argument('--num-blocks', type=int, default=16)
    parser.add_argument('--num-layers', type=int, default=8)
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--noiseL', type=int, default=200)
    args = parser.parse_args()

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = RDN(scale_factor=args.scale,
                num_channels=3,
                num_features=args.num_features,
                growth_rate=args.growth_rate,
                num_blocks=args.num_blocks,
                num_layers=args.num_layers).to(device)

    state_dict = model.state_dict()
    for n, p in torch.load(args.weights_file, map_location=lambda storage, loc: storage).items():
        if n in state_dict.keys():
            state_dict[n].copy_(p)
        else:
            raise KeyError(n)

    model.eval()
# load data info
    print('Loading data info ...\n')
    files_source = glob.glob(os.path.join('data', args.image_file, '*.jpg'))
    files_source.sort()
    # process data
    psnr_test = 0
    ssim_test = 0
    mse_test = 0
    
    
    hr = pil_image.open(args.image_file).convert('RGB')

    hr = np.expand_dims(np.array(hr).astype(np.float32).transpose([2, 0, 1]), 0) / 255.0
    hr = torch.from_numpy(hr).to(device)

    noise = torch.FloatTensor(hr.size()).normal_(mean=0, std=args.noiseL / 255.).to(device)

    input = hr + noise




    with torch.no_grad():
        since = time.time()
        preds = model(input).squeeze(0)
        time_elapsed = time.time()-since
    print('Running complete in {:,.5f}s'.format(time_elapsed))
   # img = np.transpose(preds, (1,2,0)) 
   # img=img.mul(255).byte()
   # plt.imshow(img)
    preds_y = convert_rgb_to_y(denormalize(preds), dim_order='chw')
    hr_y = convert_rgb_to_y(denormalize(hr.squeeze(0)), dim_order='chw')
    from torchvision import utils as vutils

    vutils.save_image(convert_rgb_to_y(denormalize(input.squeeze(0)), dim_order='chw'), args.image_file.replace('.jpg', '_addNoise.jpg'), normalize=True)


    preds_y = preds_y[args.scale:-args.scale, args.scale:-args.scale]
    hr_y = hr_y[args.scale:-args.scale, args.scale:-args.scale]
    
    print(hr_y.shape,preds_y.shape)
    psnr = calc_psnr(hr_y, preds_y)
    print('PSNR: {:.2f}'.format(psnr))
    
    output = denormalize(preds).permute(1,2,0).byte().cpu().numpy() 
    output = pil_image.fromarray(output).convert('L')


    output.save(args.image_file.replace('.jpg', '._addNoise_rdn.jpg'.format(args.scale)))
    
