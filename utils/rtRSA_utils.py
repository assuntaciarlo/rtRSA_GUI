# -*- coding: utf-8 -*-
"""
Created on Thu Nov 24 12:06:30 2022

@author: aciarlo@unisa.it

"""

import numpy as np
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface
import os, pickle

class rtRSA_data():
    
    def __init__(self, sub_name):
        
        """
        Initialization of the class. 
              
                
        """
        self.name = sub_name
        #representational dissimilarity matrix
        self.RDM = []
        #t-values of the base stimuli (NrOfCoordinates X NrOfBaseStimuli)
        self.base_patterns = []
        #coordinates of the ROI in the functional native space (FMR) from 
        #which the t-values of the base stimuli are extracted
        self.func_coords = []
        #name of the base stimuli
        self.conditions = []
        #dimension of the functional data (needed for voxels selection with searchlight)
        self.vol_dim = []
      
    def save(self,path):
        
        pickle.dump(self,open(path,'wb'))
        return self
        
    def load(self,path):
        
        return pickle.load(open(path,'rb'))
    
    def sort_conditions(self):
        
        idx_sort = np.argsort(self.conditions)
        self.conditions = [self.conditions[idx] for idx in idx_sort]
        self.base_patterns = [self.base_patterns[idx] for idx in idx_sort]

        
   

        
       
        
