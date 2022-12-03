# -*- coding: utf-8 -*-
"""
Created on Wed Nov 23 16:46:04 2022

@author: aciarlo@unisa.it

python gui for rt-RSA based neurofeedback

"""

from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import os, sys, pickle
from functools import partial
from utils.rtRSA_utils import rtRSA_data
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface
import numpy as np
        

class Window(QMainWindow):
    
    def __init__(self, parent=None):

        QMainWindow.__init__(self, parent)
        self.showed = 0
        self.setWindowTitle("rtRSA GUI")
        self.resize(500, 100)
        self.create_main_frame()
         
        
    def initialize_rtRSA_obj(self):
    
        sub_id = self.sub_id.text()
        self.sub_dir = os.getcwd().replace('\\','/')+'/outdata/'+sub_id
        
        rtRSA_obj = rtRSA_data(sub_id)
        
        #check if the rtRSA object has already been created for the current participant
        if os.path.exists(self.sub_dir+'/'+sub_id+'_rtRSA.pkl'):
            
            #load previuosly created rtRSA object
            self.usrMsg1.setText('rtRSA object '+sub_id+' has been loaded.')
            self.rtRSA_obj = rtRSA_obj.load(self.sub_dir+'/'+sub_id+'_rtRSA.pkl')           
            
        else:
            
            #create a new rtRSA object
            if not(os.path.exists(self.sub_dir)):
                os.mkdir(self.sub_dir)    
                
            self.rtRSA_obj = rtRSA_obj.save(self.sub_dir+'/'+sub_id+'_rtRSA.pkl')     
            self.usrMsg1.setText("rtRSA object '"+self.sub_dir+'/'+sub_id+'_rtRSA.pkl'+"' has been created")
                      
        
        #enable buttons for the next steps
        self.button2.setEnabled(True) #enable t-values extraction
      
      
        
    def extract_tvalues(self):
    
        '''    
        Parameters
        ----------
        
        Returns
        -------
        None.
    
        '''
        
        self.usrMsg3.setText(' ')

        #only for TBV on the localhost for now
        #TO DO: allow the user to specify a different ip for the TBV computer 
        
        TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        
        #get voi index from user input
        voi_idx = int(self.voi.text())
        #get ctr map index from user input
        ctr_idx = int(self.ctr.text())
        
        if TBV.get_current_time_point()[0] == TBV.get_expected_nr_of_time_points()[0] and \
        TBV.get_nr_of_rois()[0]>0: 
            
            #coordinates of voxels of the current loaded roi
            coord_roi_voxels = np.array(TBV.get_all_coords_of_voxels_of_roi(voi_idx)[0]).astype(int)
            
            
            if len(self.rtRSA_obj.func_coords)==0:                
                #read some data from the first run
                #save functional coordinates and data dimensions
                self.rtRSA_obj.func_coords = coord_roi_voxels
                self.rtRSA_obj.vol_dim = TBV.get_dims_of_functional_data()[0]
                
            #check if the current coordinates corresponds with the previous coordinates
            #stored in the rtRSA_data object (e.g., for missing intrasession alignment)
                
            if len(coord_roi_voxels) != len(self.rtRSA_obj.func_coords) or \
                np.not_equal(coord_roi_voxels,self.rtRSA_obj.func_coords).all():
                self.usrMsg3.setText('Current ROI is different from the previous one!\n'\
                                     'Check the selected ROI or the TBV IntraSession Alignment settings')
            else:
                #get current condition name
                prj_name = TBV.get_project_name()[0]
                
                
                if prj_name in self.rtRSA_obj.conditions: #update a previously loaded condition 
                    
                    cond_idx = self.rtRSA_obj.conditions.index(prj_name)
                    self.rtRSA_obj.base_patterns[cond_idx] = [TBV.get_map_value_of_voxel(ctr_idx,coord)[0] 
                                    for coord in coord_roi_voxels]
                else:
                    #insert a new condition in the currently loaded rtRSA object and save it
                    self.rtRSA_obj.base_patterns.append([TBV.get_map_value_of_voxel(ctr_idx,coord)[0] 
                                    for coord in coord_roi_voxels])
                    
                    self.rtRSA_obj.conditions.append(prj_name) 
                    
                #sort patterns and conditions in alphabetic order
                self.rtRSA_obj.sort_conditions()
                self.rtRSA_obj.save(self.sub_dir+'/'+self.sub_id.text()+'_rtRSA.pkl')
                
                self.usrMsg3.setText('Extracted t-values for condition: '+ prj_name+'\nrtRSA object updated')
        else:
            self.usrMsg3.setText("Can't extract t-values. Check that the full GLM has been computed"+
                                 " and a ROI is loaded in TBV!")
    
    def create_main_frame(self):
        
        self.main_frame = QWidget()
        
        hbox = QHBoxLayout()
        hbox.setDirection(QBoxLayout.LeftToRight)
        hbox.setAlignment(Qt.AlignLeft)
        
        
        subIDLabel = QLabel(self)
        subIDLabel.setText('Subject ID:')
        self.sub_id = QLineEdit(self)
        self.rtRSA_obj = [] 
        self.sub_dir = os.getcwd().replace('\\','/')+'/outdata/'+self.sub_id.text()
        
        button1 = QPushButton("Create/Load rtRSA object",self)
        button1.clicked.connect(self.initialize_rtRSA_obj)
        
        hbox.addWidget(subIDLabel)
        hbox.addWidget(self.sub_id)
        hbox.addStretch()
        hbox.addWidget(button1)

        hbox1 = QHBoxLayout()
        hbox1.setDirection(QBoxLayout.LeftToRight)
        
        self.usrMsg1 = QLabel(self)
        self.usrMsg1.setText('')
        
        hbox1.addWidget(self.usrMsg1)
        
        hbox2 = QHBoxLayout()
        hbox2.setDirection(QBoxLayout.LeftToRight)
        hbox2.addStretch()
        
        voiLabel = QLabel(self)
        voiLabel.setText('VOI index:')
        self.voi = QLineEdit(self)
        self.voi.setValidator(QDoubleValidator(0,100,0))
        self.voi.setText('0')
        ctrLabel = QLabel(self)
        ctrLabel.setText('Contrast index:')
        self.ctr = QLineEdit(self)
        self.ctr.setValidator(QDoubleValidator(0,100,0))
        self.ctr.setText('0')
        
        self.button2 = QPushButton("Extract t-values",self)
        self.button2.setEnabled(False) #start with this button disable
        self.button2.clicked.connect(self.extract_tvalues)

        
        hbox2.addWidget(voiLabel)
        hbox2.addWidget(self.voi)
        hbox1.addStretch()
        hbox2.addWidget(ctrLabel)
        hbox2.addWidget(self.ctr)
        hbox1.addStretch()
        hbox2.addWidget(self.button2)
        
        hbox3 = QHBoxLayout()
        hbox3.setDirection(QBoxLayout.LeftToRight) 
        
        
        self.usrMsg3 = QLabel(self)
        self.usrMsg3.setText('')
        hbox3.addWidget(self.usrMsg3)
        
        vbox = QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addLayout(hbox1)
        vbox.addLayout(hbox2)
        vbox.addLayout(hbox3)
        
        self.main_frame.setLayout(vbox)        
        self.setCentralWidget(self.main_frame)
        
            

if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    sys.exit(app.exec())
    

