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
from utils.searchlight_utils import searchlight
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface
import numpy as np
from time import sleep


class Window(QMainWindow):
    
    def __init__(self, parent=None):

        QMainWindow.__init__(self, parent)
        self.showed = 0
        self.setWindowTitle("rtRSA GUI")
        self.resize(900, 200)
        self.create_main_frame()
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowMaximizeButtonHint)
        
    def initialize_rtRSA_obj(self):
        
        # get current subject folder from TBV
        tbv = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        # get TBV watch folder 
        tbv_target_folder =  tbv.get_target_folder()[0]
    
        sub_id = self.sub_id.text()
        
        #to save rtRSA output in the current wdir
        #self.sub_dir = os.getcwd().replace('\\','/')+'/outdata/'+sub_id
        
        # (assuming /....dicom_folder...../TBVFiles/TargetFolder/)
        idx =[i for i, x in enumerate(tbv_target_folder) if x == '/']
        self.sub_dir = tbv_target_folder[:idx[-3]]+'/rtRSA_output'

        #empty rtRSA object
        rtRSA_obj = rtRSA_data(sub_id)
        
        #check if the rtRSA object has already been created for the current participant
        if os.path.exists(self.sub_dir+'/sub.info'):
            
            #load previuosly created rtRSA object
            self.rtRSA_obj = rtRSA_obj.load(self.sub_dir)
            self.usrMsg1.setText('rtRSA object '+sub_id+' has been loaded.')
            self.button4.setEnabled(True) #enable voxels selection
            
        else:
            
            #check if the rtRSA output directory already exists
            if not(os.path.exists(self.sub_dir)):
                os.mkdir(self.sub_dir)
                
            self.rtRSA_obj = rtRSA_obj.save(self.sub_dir)     
            self.usrMsg1.setText("rtRSA object has been created in "+self.sub_dir)
            
                      
        
        #enable buttons for the next steps
        self.button2.setEnabled(True) #enable t-values extraction
        self.button3.setEnabled(True) #enable functional coordinates update
             
        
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
                
                self.button4.setEnabled(True) #enable voxel selection

                
            #check if the current coordinates corresponds to the previous coordinates
            #stored in the rtRSA_data object (e.g., for missing intrasession alignment)
                
            if len(coord_roi_voxels) != len(self.rtRSA_obj.func_coords) or \
                np.not_equal(coord_roi_voxels,self.rtRSA_obj.func_coords).all():
                
                self.usrMsg3.setStyleSheet("color: red;")
                sleep(0.5)
                self.usrMsg3.setText('The current ROI is different from the previous one!\n'\
                                     'Check the selected ROI or the TBV IntraSession Alignment settings.')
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
                self.rtRSA_obj.save(self.sub_dir) # NOTE: could be revoved if the save on exit works
                self.usrMsg3.setStyleSheet("color: black;")
                sleep(0.5)
                self.usrMsg3.setText('Extracted t-values for condition: '+ prj_name+'\nrtRSA object has been updated.')
        else:
            self.usrMsg3.setStyleSheet("color: red;")
            sleep(0.5)
            self.usrMsg3.setText("Can't extract t-values. Check that the full GLM has been computed"+
                                 " and a ROI is loaded in TBV!")
            
    def update_functional_coords(self):
        
        '''
        Update functional coordinates
        
        '''
        self.usrMsg3.setText(' ')

        #TO DO: allow the user to specify a different ip for the TBV computer 

        TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555) 
        if TBV.get_current_time_point()[0] == TBV.get_expected_nr_of_time_points()[0] and \
        TBV.get_nr_of_rois()[0]>0: 
            coord_roi_voxels = np.array(TBV.get_all_coords_of_voxels_of_roi(int(self.voi.text()))[0]).astype(int)
            self.rtRSA_obj.func_coords = coord_roi_voxels
            self.usrMsg3.setStyleSheet("color: black;")
            sleep(0.5)
            self.usrMsg3.setText("Functional coordinates has been updated.")
        else:
            self.usrMsg3.setStyleSheet("color: red;")
            sleep(0.5)
            self.usrMsg3.setText("No ROI available!")
               
    def save_on_quit(self):
        
        reply = QMessageBox.question(self, 'Message',
            "Do you want to save changes?",QMessageBox.Save| QMessageBox.Discard)

        if reply == QMessageBox.Save:
            sub_id = self.sub_id.text()
            self.rtRSA_obj.save(self.sub_dir)
            print('rtRSA outputs saved to folder: '+ self.sub_dir)
            app.quit()
        elif reply ==QMessageBox.Discard:
            app.quit()
        
        
        
    def create_main_frame(self):
        
        self.main_frame = QWidget()
        #self.resize(900, 200)
        
        hbox = QHBoxLayout()
        hbox.setDirection(QBoxLayout.LeftToRight)
        hbox.setAlignment(Qt.AlignLeft)
        
        
        subIDLabel = QLabel(self)
        subIDLabel.setText('Subject ID:')
        self.sub_id = QLineEdit(self)
        self.rtRSA_obj = rtRSA_data('') # create an istance for the rtRSA_obj
        self.sub_dir = []
        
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
        hbox2.addStretch()
                
        #update functional coords
        self.button3 = QPushButton("Change functional coordinates",self)
        self.button3.setEnabled(False) #start with this button disabled
        self.button3.clicked.connect(self.update_functional_coords)
        hbox2.addWidget(self.button3)
        
        hbox3 = QHBoxLayout()
        hbox3.setDirection(QBoxLayout.LeftToRight) 
                
        self.usrMsg3 = QLabel(self)
        self.usrMsg3.setText('')
        hbox3.addWidget(self.usrMsg3)
        
        hbox4 = QHBoxLayout()
        hbox4.setDirection(QBoxLayout.LeftToRight)
        self.usrMsg4 = QLabel(self)
        self.usrMsg4.setText('')
        self.button4 = QPushButton("Run voxels selection",self)
        self.button4.setEnabled(False) #start with this button disabled
        self.button4.clicked.connect(lambda: searchlight(self.rtRSA_obj, self.usrMsg4))
        hbox4.addWidget(self.button4)
        hbox4.addStretch()
        hbox4.addWidget(self.usrMsg4)
        
        vbox = QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addLayout(hbox1)
        vbox.addLayout(hbox2)
        vbox.addLayout(hbox3)      
        vbox.addLayout(hbox4)    
        

        self.main_frame.setLayout(vbox)  
        self.scrollArea = QScrollArea()
        self.scrollArea.setWidget(self.main_frame)
        self.scrollArea.setWidgetResizable(True)
        self.setCentralWidget(self.scrollArea)
        
        #save rtRSA object on closing
        app.aboutToQuit.connect(self.save_on_quit) #Maybe too late, change exit condition to include cancel option!!!


if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    sys.exit(app.exec())
    

