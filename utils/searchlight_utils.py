# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 00:54:10 2022

@author: aciarlo@unisa.it

"""


import numpy as np

from tqdm import tqdm

from sklearn import neighbors
from scipy.stats import spearmanr, pearsonr
from .rdm_utils import upper_tri, compute_RDM, plot_rdm
import math
import cc3d
from .roi import write_roi
import matplotlib.pyplot as plt
import seaborn as sns
from numpy_indexed import indices

from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree


def get_searchlight_neighbors(mask, radius=2, allow_overlap=True, shape='sphere'):
    
    '''
    
    This function computes spheric/cubic searchlight neighbourhood from seeds obtained 
    from the given mask. The case in which the seed-mask is different from the 
    initial mask is not supported for now.
    
    Parameters
    ----------
    
    mask : 3D numpy array
        mask volume from which to compute searchlight seeds and neighbourhoods.
    
    radius: float
        radius of the spheric searchlight in voxels.
        
    allow_overlap: bool
        if True (default) allows overlap between neighbourhoods of different 
        seeds.
    shape: string
        'sphere' -> spheric searchlight
        'cube' -> cubic searchlight
        
    Returns
    ----------
    A : sparse.lil.lil_matrix
        scipy lil_matrix object containing neighbourhood graphs.
    
    sphere_size : 1D numpy array
        sizes of the computed spheric neighbourhoods (useful for NaN check).
        
    rows : list of lists
        list of indices of neighbourhood voxels for each seed. Indices match the 
        output mask_coords.
        
    mask_coords : list of tuples
        list of tripletes containing the mask coordinates.   
        
    '''
    
    
    # if shape =='cube':
    #     radius=radius*math.sqrt(2) #to include also voxels on the diagonal

    # obtain a list of triplets of coordinates in native space from input mask
    mask_coords = np.where(mask==1) 
    mask_coords = list(mask_coords)
    
    mask_coords = [(x,y,z) for x, y, z in zip(mask_coords[0],mask_coords[1],mask_coords[2])]
    
    #use all the voxels within the mask as seed
    seeds = mask_coords
     
    # For each seed, get coordinates of the nearest voxels, just in case seed-mask and 
    #initial mask are different, but this case is not supported for now
    nearests = []
    for sx, sy, sz in seeds:
        nearest = (sx, sy, sz)
        try:
            nearests.append(mask_coords.index(nearest))
        except ValueError:
            nearests.append(None)
    
    if shape == 'sphere':
        clf = neighbors.NearestNeighbors(radius=radius)
        nbr = clf.fit(mask_coords)
        #Neighbourhoods are restricted the points at a distance lower than radius.
        A = nbr.radius_neighbors_graph(seeds)
        #Convert this matrix to List of Lists format.
        A = A.tolil()
    else:
        coords = np.array(mask_coords)
        N = coords.shape[0]
        # initialize a sparse adjacency matrix
        A = lil_matrix((N, N), dtype=bool)
        # build a KD-tree from voxel coordinates for fast neighbor search
        tree = cKDTree(coords)
        # for each voxel, find all neighboring voxels within a Chebyshev (L_inf) distance <= radius
        neighbors_list = tree.query_ball_tree(tree, r = radius, p = np.inf)
        # fill the adjacency matrix with the neighbors
        for i, neighbor_points in enumerate(neighbors_list): 
            A[i, neighbor_points] = True
    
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
    This function takes a list of the data containing 3D t/beta maps (flatten)
    for each experimental condition and computes the RDM for each searchlight 
    specified in rows.
    
    Parameters
    ----------
    
    data : 2D numpy array [number of conditions]x[number of voxels]
        each row  containing t/beta values for an 
        experimental condition within the given mask.
        
    rows : list of lists
        list of indices of neighbourhood voxels for each seed. Indices match the 
        mask coordinates.
        
    Returns
    ----------
    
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
    This function performs the comparison between the current searchlight RDM 
    and the model RDM, assigning the comparison metric value to the searchlight
    center.
    
    Parameters
    ----------
    
    rdm : 1D numpy array
        upper triangular part of the RDM of the current searchlight.
        
    model_RDM : 1D numpy array
        upper triangular part of the model RDM.
    
    coord :
        
    metric_vol : 3D numpy array
        volume (to be updated) containing the comparison metric values
    
    metric : string
        metric to use for the comparison
        'spearman' -> Spearman correlation
        'pearson'  -> Pearson's correlation'
        
    Returns
    ----------
    
    metric_vol : 3D numpy array
        updated volume containing the comparison metric values
    
    '''
    
    if metric.lower() == 'spearman':
        
        rho,p = spearmanr(rdm, model_rdm)
        
        if not(np.isnan(rho)):
            metric_vol[coord] = rho
            
    elif metric.lower() == 'pearson':
        
        rho,p = pearsonr(rdm.ravel(),model_rdm.ravel())
        
        if not(np.isnan(rho)):
            metric_vol[coord] = rho
                
    else:
        raise ValueError('Spearman and Pearson correlation are the only supported metrics. '+
                         'Change the metric value to either Spearman or Pearson')
    
    return metric_vol

def model_comparison_mean(rdm, model_rdm, row, coords, metric_vol, avg_count, metric = 'Spearman'):
    
    '''
    This function performs the comparison between the current searchlight RDM 
    and the model RDM, assigning the comparison metric value to all the voxels
    of the current searchlight.
    
    Parameters
    ----------
    
    rdm : 1D numpy array
        upper triangular part of the RDM of the current searchlight.
        
    model_RDM : 1D numpy array
        upper triangular part of the model RDM.
    
    coords : 2D numpy array
        vector of mask cordinates
        
    metric_vol : 3D numpy array
        volume (to be updated) containing the comparison metric values
    
    avg_count : 3D numpy array
        volume (to be updated) containing for each voxels the number of 
        searchlight in which it participates
        
    metric : string
        metric to use for the comparison
        'spearman' -> Spearman correlation
        'pearson'  -> Pearson's correlation'
        
    Returns
    ----------
    
    metric_vol : 3D numpy array
        updated volume containing the comparison metric values
        
    avg_count : 3D numpy array
        updated volume containing for each voxels the number of 
        searchlight in which it participates
    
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
                
    elif metric.lower() == 'pearson':
        rho,p = pearsonr(rdm.ravel(),model_rdm.ravel())
        
        if not(np.isnan(rho)):
            for idx in row:
                metric_vol[coords[idx]] += rho
                avg_count[coords[idx]] +=1
        
    else:
        raise ValueError('Spearman and Pearson correlation are the only supported metrics. '+
                         'Change the metric value to either Spearman or Pearson')
    
    return metric_vol,avg_count          

def model_comparison_median(rdm, model_rdm, row, metric_dict, metric = 'Spearman'):
    
    '''
    This function performs the comparison between the current searchlight RDM 
    and the model RDM, assigning the comparison metric value to all the voxels
    of the current searchlight. Then the median is taken for each voxel.
    
    Parameters
    ----------
    
    rdm : 1D numpy array
        upper triangular part of the RDM of the current searchlight.
        
    model_RDM : 1D numpy array
        upper triangular part of the model RDM.
        
    metric_dict : dict
        dictionary of metric values for each mask voxel. Keys are mask voxels indices.
        
    metric : string
        metric to use for the comparison
        'spearman' -> Spearman correlation
        'pearson'  -> Pearson's correlation'
        
    Returns
    ----------
    
    metric_list : list
        updated list of metric values for each searchlight voxel 

    '''  
    
    if metric.lower() == 'spearman':
        
        rho,p = spearmanr(rdm, model_rdm)
        
        #it might happen to have rho=nan for 2-voxels searchlights.
        #I left 0 for those cases in the final map and they are not taken into account for the averages
        #Should I remove that voxel in the later steps?
        
        if not(np.isnan(rho)):
            for idx in row:
                metric_dict[idx] += [rho]
                
    elif metric.lower() == 'pearson':
        rho,p = pearsonr(rdm.ravel(),model_rdm.ravel())
        
        if not(np.isnan(rho)):
            for idx in row:
                metric_dict[idx] += [rho]
                
    else:
        raise ValueError('Spearman and Pearson correlation are the only supported metrics. '+
                         'Change the metric value to either Spearman or Pearson')
    
    return metric_dict

def compare_model_RDM(RDMs, model_RDM, rows, mask, mask_coords, comp_type='mean', metric = 'Spearman', n_jobs = -1):
    
    '''
    Compare RDMs computed  for each searchlight with the model RDM
    
    Parameters 
    ----------
    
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
        'mean' ->  for each searchlight it assigns the metric value to all the 
                voxels and then averages across different searclight
        'center' -> for each searchlight it assigns the metric value to the center
        'median' -> for each searchlight it assigns the metric value to all the voxels and then
                compute the median at each voxel if it belonged to more than one searchlights 
        
    metric : string
        metric to use for RDM - model comparison. Default Spearman. Only 
        Spearman supported for now.
        
    n_jobs : int
        number of core to use. Default -1. 
    
    Returns
    -----------
    metric_vol : 3D numpy array
        volume of the metric values obtained from the comparison with the model
        RDM. For each searchlight the metric value is assigned to the center. 
        
    '''
    
    if comp_type.lower() == 'center':
        i=0
        metric_vol = np.zeros(mask.shape)
        for rdm in tqdm(RDMs, desc='Evaluating similarity with model for each searchlight (center)'):
            metric_vol = model_comparison_center(rdm, model_RDM, mask_coords[i], metric_vol, metric) 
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

    elif comp_type.lower() == 'median':
        i=0
        metric_vol = np.zeros(mask.shape)
        metric_dict = {key: [] for key in range(len(RDMs))}
        for rdm in tqdm(RDMs, desc='Evaluating similarity with model for each searchlight (median)'):
            metric_dict = model_comparison_median(rdm, model_RDM, rows[i], metric_dict, metric)
            i+=1

        ## compute median at each voxel and convert to 3D volume
        for i in range(len(RDMs)):
            metric_vol[mask_coords[i]] = np.median(metric_dict[i])
        return metric_vol

    else:
        raise ValueError('Saving mode for metric can be only "center", "mean" or "median"')


def tval_masking(data,mask,roi_coords,mask_thr,cluster_thr, logger):
    
    '''
    Perform further masking based on activity level of the experimental conditions
    
    Parameters
    ----------
    
    data : 2D numpy array [n conditions] x [n voxels]
        base patterns
             
    mask : 3D numpy array
        mask volume.
        
    roi_coords : 2D numpy array [n voxels] x 3
        functional coordinates of the mask volume
        
    mask_thr : int
        percentage threshold for initial voxel selection based on univariate activation
        
    cluster_thr : int
        minimum allowed cluster size
        
    logger : RootLogger class
        logging object
    
    Returns
    ----------
    
    new_mask : 3D numpy array
        mask volume after univariate thresholding
    
    data : 2D numpy array [n conditions] x [n voxels]
        base patterns after univariate thresholding
    
    '''
    
    def internal_logger(msg,logger):
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)
    
    mask_thr_bottom = int(mask_thr.strip().split('-')[0])
    mask_thr_top = int(mask_thr.strip().split('-')[1])

    #eliminate mask_thr_bottom% of voxels with lowest activity level, and mask_thr_top% of voxels with highest activity level
    excluded_voxels_bottom = np.round(mask_thr_bottom*data.shape[1]/100).astype(int)
    excluded_voxels_top = np.round(mask_thr_top*data.shape[1]/100).astype(int)
    
    temp_mask = np.ones(data.shape)

    for i,pattern in enumerate(data):
        
        idx = np.argsort(abs(pattern)) # sort in ascending order, abs -> like F-map
        idx_bottom = idx[:excluded_voxels_bottom]
        temp_mask[i,idx_bottom]=0
        idx_top = idx[excluded_voxels_top:]
        temp_mask[i,idx_top]=0
       
    final_mask = (temp_mask == 1).any(axis=0) # OR across conditions 
    
    for coord in roi_coords:
        mask[coord[0],coord[1],coord[2]]=1
        
    #check searchlight dimensions to avoid single values, only needed is tval_masking is used
    #since the initial mask might be not always fully connected
    new_mask, final_new_mask = remove_dust(mask,roi_coords[np.logical_not(final_mask),:],cluster_thr)

    internal_logger('Initial mask size (before tvals thresholding): {}'.format(np.sum(mask).astype(int)), logger)
    internal_logger('Mask size after tvals thresholding: {}'.format(np.sum(new_mask).astype(int)), logger)

    return new_mask, data[:,final_new_mask]

        
def tval_masking_old(data,mask,roi_coords,mask_thr,cluster_thr, logger):
    
    '''
    Perform further masking based on activity level of the experimental conditions
    
    Parameters
    ----------
    
    data : 2D numpy array [n conditions] x [n voxels]
        base patterns
             
    mask : 3D numpy array
        mask volume.
        
    roi_coords : 2D numpy array [n voxels] x 3
        functional coordinates of the mask volume
        
    mask_thr : int
        percentage threshold for initial voxel selection based on univariate activation
        
    cluster_thr : int
        minimum allowed cluster size
        
    logger : RootLogger class
        logging object
    
    Returns
    ----------
    
    new_mask : 3D numpy array
        mask volume after univariate thresholding
    
    data : 2D numpy array [n conditions] x [n voxels]
        base patterns after univariate thresholding
    
    '''
    
    def internal_logger(msg,logger):
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)
            
    #eliminate mask_thr% of voxels with lowest activity level
    num_excluded_voxels = np.round(mask_thr*data.shape[1]/100).astype(int)
    
    temp_mask = np.ones(data.shape)
    
    for i,pattern in enumerate(data):
        
        idx = np.argsort(abs(pattern)) # sort in ascending order, abs -> like F-map
        idx = idx[:num_excluded_voxels]
        temp_mask[i,idx]=0
       
    final_mask = (temp_mask == 1).any(axis=0) # OR across conditions 
    
    for coord in roi_coords:
        mask[coord[0],coord[1],coord[2]]=1
        
    #check searchlight dimensions to avoid single values, only needed is tval_masking is used
    #since the initial mask might be not always fully connected
    new_mask, final_new_mask = remove_dust(mask,roi_coords[np.logical_not(final_mask),:],cluster_thr)

    internal_logger('Initial mask size (before tvals thresholding): {}'.format(np.sum(mask).astype(int)), logger)
    internal_logger('Mask size after tvals thresholding: {}'.format(np.sum(new_mask).astype(int)), logger)

    return new_mask, data[:,final_new_mask]

def remove_dust(mask, coords_to_delete, min_size):
    
    '''
    Revome clusters of size lower than min_size from the initial mask if not 
    fully connected or already contains small clusters

    Parameters
    ----------
    
    mask : 3D numpy array
        mask volume
        
    coords_to_delete : 2D numpy array [n voxels] x 3
        coordinates of the voxels to be removed from mask according to the 
        tvals thresholding 
        
    min_size : int
        minimum allowed cluster size
    
    Returns
    ----------
    
    new_mask : 3D numpy array 
        boolean final mask volume 
        
    new_mask (flatten) : 1D array
        boolean final mask flatten
        
        
    '''
    new_mask = mask.copy()
    for coord in coords_to_delete:
        new_mask[coord[0],coord[1],coord[2]]=0
    
    #connectivity 6 otherwise we can't use a 1 radius searchlight
    labels_out = cc3d.connected_components(new_mask, connectivity = 6, delta=0) #return a 3D volume where each cluster has a label (1,..n)
    comp_size = []
    
    #get size of each detected cluster
    for i in range(1,len(np.unique(labels_out))):
        comp_size.append(np.sum(labels_out==i))
    
    #NOTE: this has to be ALWAYS TRUE   
    comp_size = np.array(comp_size)
    idx = np.where(comp_size <= 3)[0]+1   #we need at least 3 6-connected voxels to use pearson without having nan   
    
    for i in idx:
        new_mask[np.where(labels_out == i)]=0
    
    #further remove small clusters
    labels_out = cc3d.connected_components(new_mask, connectivity = 26, delta=0) #return a 3D volume where each cluster has a label (1,..n)
    comp_size = []
    
    #get size of each detected cluster
    for i in range(1,len(np.unique(labels_out))):
        comp_size.append(np.sum(labels_out==i))
    
    comp_size = np.array(comp_size)
    idx = np.where(comp_size <= min_size)[0]+1
    
    for i in idx:
        new_mask[np.where(labels_out == i)]=0
    
    return new_mask.astype(bool), new_mask[mask.astype(bool)].astype(bool)
    
    
    
def searchlight(rtRSA_obj, sub_dir, logger = None):

    '''
    This function performs RDM-based searchlight voxel selection in order to 
    obtain the final set of voxels to be used during the NF runs
    
    Parameters
    ----------
    
    rtRSA_obj : rtRSA_data class
        class storing rtRSA data
        
    sub_dir : string
        folder where the rtRSA outputs are stored
    
    logger : RootLogger class
        logging object
   
    
    '''
    
    def internal_logger(msg,logger):
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)
        
    
    #read searchlight info from the current searchligth.cfg file

    radius = rtRSA_obj.searchlight_config['radius']   
    search_mode = rtRSA_obj.searchlight_config['search_mode']
    search_shape = rtRSA_obj.searchlight_config['search_shape']
    perc_thr = rtRSA_obj.searchlight_config['rho_percentile_thr']
    cluster_thr = rtRSA_obj.searchlight_config['min_cluster_size']
    voxel_thr = rtRSA_obj.searchlight_config['min_voxel_number']
    metric = rtRSA_obj.searchlight_config['metric']
    univ_mask_thr = rtRSA_obj.searchlight_config['univ_mask_thr']
    roi_coords = rtRSA_obj.func_coords.astype(int)
    func_dim = rtRSA_obj.vol_dim
    model_rdm = rtRSA_obj.modelRDM
    data = np.array(rtRSA_obj.base_patterns) #n_observastions x n_voxels

    #rearrange base patterns to fit python convention for the coordinates order
    #which is different from TBV
    mask = np.zeros(func_dim) 

    for coord in roi_coords:
            mask[coord[0],coord[1],coord[2]]=1
            
    roi_coords_python = [list(coords) for coords in zip(np.where(mask==1)[0],np.where(mask==1)[1],np.where(mask==1)[2])]
    roi_coords_python =np.array(roi_coords_python).astype(int)
    
    python_indices = indices(roi_coords,roi_coords_python)
    
    # reorder data using python convention
    data = data[:,python_indices]
    roi_coords = roi_coords_python
    
    #create 3D mask from functional coordinates
    mask = np.zeros(func_dim) 
        
    # further masking based on activity level of the experimental conditions
    if rtRSA_obj.searchlight_config['univariate_masking']:
        mask, data = tval_masking(data,mask,roi_coords,univ_mask_thr,cluster_thr, logger)
    else:
        for coord in roi_coords:
            mask[coord[0],coord[1],coord[2]]=1
    
    # get searchlight coordinates
    internal_logger('Computing seed neighbourhoods within the given mask.', logger)        
    neighbors, search_sizes, rows, mask_coords = get_searchlight_neighbors(mask, radius=radius, shape = search_shape)
    internal_logger('Done.', logger)
    
    
    # compute RDM for each searchlight
    internal_logger('Get searchlight RDMs', logger)
    RDMs = get_serchlight_RDMs(data,rows)
    internal_logger('Done.', logger)
    
    # compare RMDs with model RDM  
    internal_logger('Compare searchlight RDMs with the model RDM', logger)
    metric_vol = compare_model_RDM(RDMs, upper_tri(model_rdm), rows, mask, 
                                         mask_coords, comp_type=search_mode, metric = metric)
    internal_logger('Done.', logger)
    
    metric_flatten = metric_vol[np.where(mask==1)].ravel()

    internal_logger('Thresholding on the metric distribution.', logger)
    rho_thr = np.percentile(metric_flatten, int(perc_thr))
    num_vox = np.sum(metric_flatten >= rho_thr)
    internal_logger('Number of voxels above threshold: {}'.format(num_vox), logger)
    
    fig = plt.figure()
    s = sns.histplot(metric_flatten, kde=True,alpha = 0.2)
    plt.title('Distributions of correlations ('+search_mode+')', size=18)
    plt.ylabel('Occurance', size=18)
    plt.xlabel(metric, size=18)
    plt.axvline(x=rho_thr, ymin=0, ymax = 5, color='r')
    y=np.max(s.lines[0].get_ydata())/2
    plt.text(rho_thr+0.05,y,'%sth percentile \nrho = %.2f \nNum voxels: %d' % (perc_thr,rho_thr,num_vox) ,fontsize = 14)
    sns.despine()
    out_file = sub_dir+'/metric_dist_thr'+str(np.round(rho_thr,2))+'_'+str(radius)+'vox_'+search_shape+'_'+search_mode+'.jpg'
    fig.savefig(out_file,bbox_inches='tight')
    plt.show()
    
    #retain at least voxel_thr voxels
    if num_vox < voxel_thr:
        
        internal_logger('The number of remaining voxels considering the input thresholding is lower then the '+\
              'minimum allowed number of voxels {0} < {1}.'.format(num_vox,voxel_thr), logger)
        internal_logger('Adjusting rho threshold to retain at least {} voxels.'.format(voxel_thr), logger)
        internal_logger('Previous rho threshold: %.3f' % rho_thr, logger)
        
        #change rho_thr to retain at least voxel_thr voxels
        idx_sort = np.argsort(metric_flatten)[::-1] # indices from sorting in descending order
        rho_thr = metric_flatten[idx_sort[voxel_thr-1]] # update the rho_threshold to retain at least voxel_thr voxels
        
    internal_logger('Current rho threshold: %.3f' % rho_thr, logger)        
    
    sel_patterns = data[:,metric_flatten>=rho_thr]
    RDM = np.corrcoef(sel_patterns)
    
    plot_rdm(RDM,rtRSA_obj.conditions,'RDM searchlight mask, thr = %.2f' %rho_thr,
         sub_dir+'/RDM_searchlight_'+str(radius)+'vox_thr'+str(np.round(rho_thr,2))+'_'+search_shape+'_'+search_mode+'.jpg')
    
    #add connected component computation on the final thresholded map
    #build 3D mask from selected voxels
    
    sel_pos_rho_mask = np.copy(mask)
    sel_pos_rho_mask[metric_vol < rho_thr] = 0

    # remove clusters < min_cluster_size voxels  
    labels_out = cc3d.connected_components(sel_pos_rho_mask, connectivity = 26, delta=0) #return a 3D volume where each cluster has a label (1,..n)
    comp_size = []
    
    #get size of each detected cluster
    for i in range(1,len(np.unique(labels_out))):
        comp_size.append(np.sum(labels_out==i))
    
    comp_size = np.array(comp_size)
    idx = np.where(comp_size <int(cluster_thr))[0]+1     
    
    # eliminate small clusters from sel_pos_rho_mask 
    #retain at least voxel_thr voxels
    k=0
    while k < len(idx) and (np.sum(sel_pos_rho_mask) - np.sum(labels_out == idx[k])) >= voxel_thr:
            sel_pos_rho_mask[np.where(labels_out == idx[k])]=0
            k+=1
            
    fig,ax = plt.subplots()
    sns.histplot(comp_size, kde=False,alpha = 0.2)
    plt.axvline(x=np.mean(comp_size),c='red')
    ax.set_title('Connected Components Sizes \n'+'{} clusters have been eliminated'.format(len(idx)))
    fig.savefig(sub_dir+'/cc3dresults_cc'+str(cluster_thr)+'vox_'+str(radius)+'vox_thr'+str(np.round(rho_thr,2))+'_'+search_shape+'_'+search_mode+'.jpg',bbox_inches='tight')
        
    internal_logger('Evaluating connected components: {} clusters have been eliminated'.format(len(idx)), logger)
        
      
    
    #compute RDM from patterns extracted from the selected voxels
    metric_vol_sel = metric_vol*sel_pos_rho_mask
    metric_flatten = metric_vol_sel[np.where(mask == 1)].ravel()
    sel_patterns_cc = data[:, metric_flatten != 0]
    RDM = np.corrcoef(sel_patterns_cc)
    internal_logger('Number of voxels after connected components: {}'.format(np.sum(metric_flatten!=0)), logger)
    
    plot_rdm(RDM, rtRSA_obj.conditions,'RDM searchlight mask cc, thr = %.2f\n Num voxels %d' %(rho_thr,np.sum(metric_flatten!=0)),
             sub_dir+'/RDM_searchlight_cc'+str(cluster_thr)+'vox_'+str(radius)+'vox_thr'+str(np.round(rho_thr,2))+'_'+search_shape+'_'+search_mode+'.jpg')
    
    #save rdm and transformed patterns 
    rtRSA_obj.RDM = 1-RDM #the original rtRSA_obj is also updated
    rtRSA_obj.sel_base_patterns = sel_patterns_cc #the original rtRSA_obj is also updated
    
    
    coords = np.where(metric_vol_sel != 0)
    sel_func_coords = np.array([[x,y,z] for x,y,z in zip(coords[0],coords[1],coords[2])])
   
    rtRSA_obj.sel_func_coords = sel_func_coords

    rtRSA_obj.save(sub_dir)

    #save the new coordinates as roi file
    write_roi(sub_dir+'/selected_voxels.roi',sel_func_coords)
    
    internal_logger('rtRSA object updated.', logger)
    internal_logger('ROI saved.', logger)
    
    
    
    
        
        

                
   



