# -*- coding: utf-8 -*-
"""
Created on Wed Jun 15 11:06:08 2022

@author: assun
"""


import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt



def write_roi(out_roi_file,coords):
    
    temp_roi_file = 'D:/DataAachen/temp.roi'
   
    
    # Read non-empty lines of the input text file
    with open(temp_roi_file, 'r') as f:
       lines = [line for line in f]
       
       
    from_slice = min(coords[:,2]) + 1 
    left = min(coords[:,0]) + 1 
    right = max(coords[:,0]) + 2
    top = min(coords[:,1]) + 1
    bottom = max(coords[:,1]) + 2
    num_voxels = coords.shape[0]
    
    #FromSlice
    lines[11] = lines[11][:-3]+str(from_slice)+'\n'
    #Left
    lines[12] = lines[12][:-3]+str(left)+'\n'
    #Right
    lines[13] = lines[13][:-3]+str(right)+'\n'
    #Top
    lines[14] = lines[14][:-3]+str(top)+'\n'
    #Bottom
    lines[15] = lines[15][:-3]+str(bottom)+'\n'
    #NrOfVoxels
    lines[16] = lines[16][:-3]+str(num_voxels)+'\n'
    
    with open(out_roi_file, 'w') as f:
        for line in lines:
            f.write(line)
        
        for c in coords:
            f.write(' '+str(c[0])+'  '+str(c[1])+'  '+str(c[2])+'\n')
            
        f.write('\n')    
        
        

def read_roi(roi_file):      
    
    
    with open(roi_file, 'r') as f:
       lines = [line for line in f] 
    coords = []
    for i in range(17,len(lines)-1):
       coords.append(np.array(lines[i][1:-1].split('  ')).astype(int))
    
    return np.array(coords), lines   
       