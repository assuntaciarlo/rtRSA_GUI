# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 00:54:10 2022

@author: aciarlo@unisa.it

"""


import numpy as np

from tqdm import tqdm

from sklearn import neighbors
from scipy.stats import spearmanr
from .rdm_utils import upper_tri, compute_RDM
import math




def get_searchlight_neighbors(mask, radius=2, allow_overlap=True,shape='sphere'):
    
    '''
    
    This function computes spheric searchlight neighborhood from seed obtained 
    from the given mask. The case in which the seed-mask is different from the 
    initial mask is not supported for now.
    
    Parameters:
    --------------------------------------------------------------------------
    
    mask : 3D numpy array
        mask volume from which to compute searchlight seeds and neighborhoods.
    
    radius: float
        radius of the spheric searchlight in mm.
        
    allow_overlap: bool
        if True (default) allows overlap between neighborhoods of different 
        seeds.
    shape: string
        'sphere' -> spheric searchlight
        'cube' -> cubic searchlight
        
    Outputs:
    --------------------------------------------------------------------------
    A : sparse.lil.lil_matrix
        scipy lil_matrix object containing neighborhood graphs.
    
    sphere_size : 1D numpy array
        sizes of the computed spheric neighborhoods (useful for NaN check).
        
    rows : list of lists
        list of indices of neighborhood voxels for each seed. Indices match the 
        output mask_coords.
        
    mask_coords : list of tuples
        list of tripletes containing the mask coordinates.   
        
    '''
    
    if shape =='cube':
        radius=radius*math.sqrt(2) #to include also voxels on the diagonal
    # obtain a list of triplets of coordinates in native space from input mask
    mask_coords = np.where(mask==1) 
    mask_coords = list(mask_coords)
    
    mask_coords = [(x,y,z) for x, y, z in zip(mask_coords[0],mask_coords[1],mask_coords[2])]
    
    #use all the voxels within the mask as seed
    seeds = mask_coords
     
    # For each seed, get coordinates of nearest voxel, just in case seed-mask and 
    #initial mask are different but this case is not supported for now
    nearests = []
    for sx, sy, sz in seeds:
        nearest = (sx, sy, sz)
        try:
            nearests.append(mask_coords.index(nearest))
        except ValueError:
            nearests.append(None)
    
    clf = neighbors.NearestNeighbors(radius=radius)
    nbr = clf.fit(mask_coords)
    #Neighborhoods are restricted the points at a distance lower than radius.
    A = nbr.radius_neighbors_graph(seeds)
    #Convert this matrix to List of Lists format.
    A = A.tolil()
    
    for i, nearest in enumerate(nearests):
        if nearest is None:
            continue
        A[i, nearest] = True
        
    # Include the voxel containing the seed itself if not masked
    
    for i, seed in enumerate(seeds):
        try:
            A[i, mask_coords.index(list(map(int, seed)))] = True
        except ValueError:
            # seed is not in the mask
            pass
        
    # .tocrs convert this matrix to Compressed Sparse Column format.
    sphere_sizes = np.asarray(A.tocsr().sum(axis=1)).ravel()
    rows = A.rows
    empty_spheres = np.nonzero(sphere_sizes == 0)[0]
    if len(empty_spheres) != 0:
        raise ValueError("These spheres are empty: {}".format(empty_spheres))

    if not allow_overlap:
        if np.any(A.sum(axis=0) >= 2):
            raise ValueError('Overlap detected between spheres')

    return A, sphere_sizes, list(rows), mask_coords
    

def get_serchlight_RDMs(data, rows, n_jobs=-1):
    
    '''
    This function takes a list of the data containing 3D t/beta maps 
    for each experimental condition and computed the RDM for each searchlight 
    specified in rows
    
    Parameters:
    --------------------------------------------------------------------------
    data : 2D numpy array [number of conditions]x[number of voxels]
        each row  containing t/beta values for an 
        experimental condition within the given mask.
        
    rows : list of lists
        list of indices of neighborhood voxels for each seed. Indices match the 
        mask coordinates.
        
    Outputs:
    --------------------------------------------------------------------------
    RDMs : list of numpy array
        each element of the list is the upper triangular part of the RDM computed
        for a specific searchlight.
    
    '''
    
    
    #I would like to parallelize but for now it causes CPU overhead
    RDMs=[]    
    for searchlight in  tqdm(rows, desc='Computing RDM for each searchlight'):
        RDMs.append(compute_RDM(data, searchlight))
         
    return RDMs


def model_comparison_center(rdm, model_rdm, coord, metric_vol, metric = 'Spearman'):
    
    '''
    '''
    
    if metric.lower() == 'spearman':
        
        rho,p = spearmanr(rdm, model_rdm)
        metric_vol[coord] = rho
          
        
    else:
        raise ValueError('Spearman correlation is the only supported metric. '+
                         'Change the metric value to Spearman')
    
    return metric_vol

def model_comparison_mean(rdm, model_rdm, row, coords, metric_vol, avg_count, metric = 'Spearman'):
    
    '''
    '''  
    
    if metric.lower() == 'spearman':
        
        rho,p = spearmanr(rdm, model_rdm)
        
        #it might happen to have rho=nan for 2-voxels searchlights.
        #I left 0 for those cases in the final map and they are not taken into account for the averages
        #Should I remove that voxel in the later steps?
        
        if not(np.isnan(rho)):
            for idx in row:
                metric_vol[coords[idx]] += rho
                avg_count[coords[idx]] +=1
        
    else:
        raise ValueError('Spearman correlation is the only supported metric. '+
                         'Change the metric value to Spearman')
    
    return metric_vol,avg_count          

def compare_model_RDM(RDMs, model_RDM, rows, mask, mask_coords, comp_type='mean', metric = 'Spearman', n_jobs = -1):
    
    '''
    compare RDMs computed  for each searchlight with the mmodel RDM
    
    Parameters: 
    --------------------------------------------------------------------------
    RDMs : list of numpy array
        each element of the list is the upper triangular part of the RDM 
        computed for a specific searchlight.
        
    model_RDM : 1D numpy array
        upper triangular part of the model RDM.
                
    mask : 3D numpy array
        mask volume.
        
    mask_coords : list of tuples
        list of tripletes containing the mask coordinates.
        
    comp_type : string
        'mean' ->  for each searchlight it assigns the metric value to alla the 
                voxels an then averages across different searclight
        'center' -> for each searchlight it assigns the metric value to the center
        
    metric : string
        metric to use for RDM - model comparison. Default Spearman. Only 
        Spearman supported for now.
    n_jobs : int
        number of core to use. Default -1. 
    
    Outputs:
    --------------------------------------------------------------------------
    metric_vol : 3D numpy array
        volume of the metric values obtained from the comparison with the model
        RDM. For each searchlight the metric value is assigned to the center.
    pval_vol : 3D numpy array
        volume of the p-values of the metric obtained from the comparison with 
        the model RDM. For each searchlight the p-value is assigned to the 
        center.   
        
    '''
    #I would like to parallelize but for now it causes CPU overhead
    
    
    if comp_type.lower() == 'center':
        i=0
        metric_vol = np.zeros(mask.shape)
        for rdm in tqdm(RDMs, desc='Evaluating similarity with model for each searchlight (center)'):
            metric_vol = model_comparison_center(rdm, model_RDM, mask_coords[i], metric_vol, 
                 metric) 
            i+=1
        return metric_vol
    
    elif comp_type.lower() == 'mean':
        i=0
        metric_sum_vol = np.zeros(mask.shape)
        avg_count_vol = np.zeros(mask.shape)
        for rdm in tqdm(RDMs, desc='Evaluating similarity with model for each searchlight (mean)'):
            metric_sum_vol, avg_count_vol = model_comparison_mean(rdm, model_RDM, rows[i], mask_coords, metric_sum_vol, 
                 avg_count_vol, metric) 
            i+=1
        return metric_sum_vol/np.where(mask, avg_count_vol, 1)
    else:
        raise ValueError('Saving mode for metric can be only "center" or "mean"')
            
    
def searchlight(rtRSA_obj, msg):


    print('ongoing')            
        
        

                
   



