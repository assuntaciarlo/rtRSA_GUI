# -*- coding: utf-8 -*-
"""
Created on Thu Nov 10 16:38:14 2022

@author: assunta ciarlo
"""
import numpy as np

def upper_tri(RDM):
    
    '''
    upper_tri returns the upper triangular index of an RDM

    Parameters:
    --------------------------------------------------------------------------
    RDM : 2D numpy array
        squareform RDM

    Outputs:
    --------------------------------------------------------------------------
    1D array : 1D numpy array
        upper triangular vector of the RDM
         
    '''
    
    # returns the upper triangle
    m = RDM.shape[0]
    r, c = np.triu_indices(m, 1)
    return RDM[r, c]

def compute_RDM(data, searchlight):
    
    '''
    
    '''
    #create new volume for the searchlight to use as mask
    X = data[:,searchlight]
    rdm = 1 - np.corrcoef(X)
    
    return upper_tri(rdm)