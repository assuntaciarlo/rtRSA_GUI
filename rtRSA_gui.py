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
from utils.extrasession_coreg import extrasession_coreg
#from utils.run_NF import run_NF
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface
import numpy as np
from time import sleep
from utils.roi_extrasession_utils import create_extrasession_roi
import subprocess
import logging
import warnings
warnings.filterwarnings('ignore')

class Window(QMainWindow):

    class ClickableLabel(QLabel):
        clicked = pyqtSignal()  # Signal to be emitted when label is clicked

        def __init__(self, parent=None):
            super().__init__(parent)

        def mousePressEvent(self, event):
            self.clicked.emit()
    
    def __init__(self, parent=None):

        QMainWindow.__init__(self, parent)
        self.showed = 0
        self.setWindowTitle("rtRSA GUI")
        self.resize(650, 400)
        self.top = 250
        self.left = 500
        self.width = 650
        self.height = 400
        self.setGeometry(self.left, self.top, self.width, self.height)
        self.create_main_frame()
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowMaximizeButtonHint)
        self.setWindowIcon(QIcon(os.getcwd() + '/icon/l2.png'))
        self.logger = []
        
    def set_log(self,path,filename):
        
        '''
        Function to log user's actions on both terminal and log file.
        The log file is opended in appending mode and saved in the rtRSA_output
        folder.
        
        Parameters
        ----------
        path: string
            path where the log file will be saved
        filename: string
            name of the log file
            
        Returns
        ----------
        rootLogger : RootLogger class
            logging object
        
        
        '''
        #create logging
        logFormatter = logging.Formatter("%(asctime)s   %(levelname)s    %(message)s")
        rootLogger = logging.getLogger()
        
        if not rootLogger.handlers:
            
            fileHandler = logging.FileHandler("{0}/{1}.log".format(path, filename))
            fileHandler.setFormatter(logFormatter)
            rootLogger.addHandler(fileHandler)
            
            consoleHandler = logging.StreamHandler()
            consoleHandler.setFormatter(logFormatter)
            rootLogger.addHandler(consoleHandler)
            rootLogger.setLevel(logging.INFO)
        
        return rootLogger
                
        
    def rtME_fit(self):
        
        '''
        Real-time multi-echo signal fitting.
        This function calls the 'rtme_fitting4TBV.py' script to perform a T2*
        weighted combination of multi-echo images in real-time. The script will 
        run as a parallel process.
        
        '''
        #open another terminal to run the script for multi-echo fitting as
        #a parallel process.
        subprocess.call('start python '+os.getcwd()+'/rtme_fitting4TBV.py', shell=True)
        
        
    def initialize_rtRSA_obj(self):

        '''
        Initialization of the rtRSA object.
        The current working directory is located from TBV. For each new participant,
        a folder 'rtRSA_output' is created under the TBVFiles folder to store the 
        rtRSA outputs. If it already exists, the rtRSA object is loaded.

        '''

        self.usrMsg1.setText(' ')

        #temproarily enable all radio buttons here already - TODO: remove this
        #self.radio_VE1.setEnabled(True)
        #self.radio_VE2a.setEnabled(True)
        #self.radio_VE2b.setEnabled(True)
        #return

        # get current subject folder from TBV
        try:
            TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        except:
            self.usrMsg1.setStyleSheet("color: red;")
            self.usrMsg1.setText('TBV connection failed: TBV network plugin is not active!')
            return

        # get TBV target folder 
        tbv_target_folder =  TBV.get_target_folder()[0]
        
        # get subject ID from user input
        sub_id = self.sub_id.text()
        
        # (assuming /....dicom_folder...../TBVFiles/TargetFolder/)
        idx =[i for i, x in enumerate(tbv_target_folder) if x == '/']
        self.sub_dir = tbv_target_folder[:idx[-3]]+'/rtRSA_output'
        

        #empty rtRSA object
        rtRSA_obj = rtRSA_data(sub_id)
        
        #check if the rtRSA object has already been created for the current participant
        if os.path.exists(self.sub_dir+'/sub.info'):
            
            #logging setup
            self.logger = self.set_log(self.sub_dir,'rtRSA_GUI')
            
            #load previuosly created rtRSA object
            self.rtRSA_obj = rtRSA_obj.load(self.sub_dir)
            
            if sub_id == self.rtRSA_obj.name:
                #check if the current sub_id matches the name of the rtRSA_obj TBV is pointing to
                self.usrMsg1.setStyleSheet("color: #d2d2d5;")
                msg = 'rtRSA object '+self.rtRSA_obj.name+' has been loaded.'
                self.usrMsg1.setText(msg)
                self.logger.info(msg)
                self.button4.setEnabled(True) # enable voxels selection
            else:
                self.usrMsg1.setStyleSheet("color: red;")
                msg = "Sub ID error: user specified ID doesn't match the rtRSA_obj TBV is pointing to ("+self.rtRSA_obj.name+")!" 
                self.usrMsg1.setText(msg)
                self.logger.error(msg)
                
        else:
            
            #check if the rtRSA output directory already exists
            if not(os.path.exists(self.sub_dir)):
                os.mkdir(self.sub_dir)
                
            #logging setup
            self.logger = self.set_log(self.sub_dir,'rtRSA_GUI')
                
            self.rtRSA_obj = rtRSA_obj.save(self.sub_dir)
            self.usrMsg1.setStyleSheet("color: #d2d2d5;")
            msg = "rtRSA object has been created in "+self.sub_dir
            self.usrMsg1.setText(msg)
            self.logger.info(msg)
            
        
        
        #enable buttons for the next steps
        self.button2.setEnabled(True) #enable t-values extraction
        self.button3.setEnabled(True) #enable functional coordinates 
        # self.button7.setEnabled(True) #enable run NF
        self.radio_VE1.setEnabled(True)
        self.radio_VE2a.setEnabled(True)
        self.radio_VE2b.setEnabled(True)
        
        
        #enable all buttons here  
        
    def extract_tvalues(self):
    
        '''    
        Extract t-values from TBV and update the rtRSA object.
        Note: a ROI has to be loaded prior to the extraction request.
    
        '''
        
        self.usrMsg3.setText(' ')

        #only for TBV on the localhost for now
        #TO DO: allow the user to specify a different ip for the TBV computer 
        
        try:
            TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        except:
            self.usrMsg3.setStyleSheet("color: red;")
            msg = 'TBV connection failed: TBV network plugin is not active!'
            self.usrMsg3.setText(msg)
            self.logger.error(msg)
            return
        
        #get voi index from user input
        voi_idx = int(self.voi.text())
        #get ctr map index from user input
        ctr_idx = int(self.ctr.text())
        
        if TBV.get_current_time_point()[0] == TBV.get_expected_nr_of_time_points()[0] and \
        TBV.get_nr_of_rois()[0]>0: 
            
            #coordinates of voxels of the currently loaded roi
            coord_roi_voxels = np.array(TBV.get_all_coords_of_voxels_of_roi(voi_idx)[0]).astype(int)
            
            
            if len(self.rtRSA_obj.func_coords)==0:                
                #read some data from the first run
                #save functional coordinates and data dimensions
                self.rtRSA_obj.func_coords = coord_roi_voxels
                self.rtRSA_obj.vol_dim = TBV.get_dims_of_functional_data()[0]
                
                self.button4.setEnabled(True) #enable voxel selection

                
            #check if the current coordinates correspond to the previous coordinates
            #stored in the rtRSA_data object (e.g., for missing intrasession alignment)
                
            if len(coord_roi_voxels) != len(self.rtRSA_obj.func_coords) or \
                np.not_equal(coord_roi_voxels,self.rtRSA_obj.func_coords).all():
                
                self.usrMsg3.setStyleSheet("color: red;")
                msg = 'The current ROI is different from the previous one!\n' +\
                                     'Check the selected ROI or the TBV IntraSession Alignment settings.'
                self.usrMsg3.setText(msg)
                self.logger.error(msg)
            else:
                
                #get current condition name (the convention for the naming is Emotion_runType)
                prj_name = TBV.get_project_name()[0].split('_')[0]
                
                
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
                self.usrMsg3.setStyleSheet("color: #d2d2d5;")
                msg = 'Extracted t-values for condition: '+ prj_name+'\nrtRSA object has been updated.'
                self.usrMsg3.setText(msg)
                self.logger.info(msg)
        else:
            self.usrMsg3.setStyleSheet("color: red;")
            msg = "Can't extract t-values. Check that the full GLM has been computed"+\
                                 " and a ROI is loaded in TBV!"
            self.usrMsg3.setText(msg)
            self.logger.error(msg)
            
    def update_functional_coords(self):
        
        '''
        Update functional coordinates in the rtRSA object
        
        '''
        self.usrMsg3.setText(' ')

        #TO DO: allow the user to specify a different ip for the TBV computer 

        try:
            TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        except:
            self.usrMsg3.setStyleSheet("color: red;")
            msg = 'TBV connection failed: TBV network plugin is not active!'
            self.usrMsg3.setText(msg)
            self.logger.error(msg)
            return

        if TBV.get_current_time_point()[0] == TBV.get_expected_nr_of_time_points()[0] and \
        TBV.get_nr_of_rois()[0]>0: 
            coord_roi_voxels = np.array(TBV.get_all_coords_of_voxels_of_roi(int(self.voi.text()))[0]).astype(int)
            self.rtRSA_obj.func_coords = coord_roi_voxels
            self.usrMsg3.setStyleSheet("color: #d2d2d5;")
            msg = "Functional coordinates has been updated."
            self.usrMsg3.setText(msg)
            self.logger.info(msg)
        else:
            self.usrMsg3.setStyleSheet("color: red;")
            msg = "No ROI available!"
            self.usrMsg3.setText(msg)
            self.logger.error(msg)
            
    def run_extrasession_coreg(self,ser1,ser2):
        
        '''
        Extrasession Coregistration step 1.
        This function calls the extrasession_coreg module to estimate the affine 
        transformation that map the functional space of a reference session to the 
        functional space of the current session using SPM in matlab
        
        Parameters
        ----------
        
        ser1: string
            dicom series number of the reference functional volume of reference
            session
        ser2: string 
            dicom series number of the reference functional volume of the current
            session
            
        '''
        
        ses1_dcm_dir = str(QFileDialog.getExistingDirectory(self, "Select the dicom directory of the 1st session"))
        extrasession_coreg(ses1_dcm_dir,ser1.text(),ser2.text())
        
    def run_extrasession_roi_creation(self):
        
        '''
        Extrasession Coregistration step 2
        This function calls the create_extrasession_roi module to create the target
        ROI for the current session. The transformation estimated in the step 1 is also
        used to update the sel_base_pattens and sel_func_coords field of the rtRSA
        object.
        
        '''
        
        create_extrasession_roi(self.sub_dir, self.rtRSA_obj)


    def run_neurofeedback(self):

        '''

        Run stimulation script for neurofeedback runs as a parallel process.
        The script needs the subject ID and the path to the rtRSA_opuput directory as input
        '''
        
        #subprocess.call('start python '+os.getcwd()+'/run_NF.py '+ self.sub_id.text() +' '+self.sub_dir, shell=True)

        interp_arg = ' -interpolate_emo=true' if self.interp_checkbox.isChecked() else ' -interpolate_emo=false'

        # Check which radio button is selected
        if self.radio_VE1.isChecked():
            # Call or execute the script for VE1
            try:
                subprocess.call('start python ' + os.getcwd() + '/run_NF.py ' + self.sub_id.text() + ' ' + self.sub_dir, shell=True)
            except Exception as e:
                print(str(e))
            print('\nPress Enter to exit...') 

            #subprocess.call('start python ' + os.getcwd() +     '/run_NF.py ' + self.sub_id.text() + ' ' + self.sub_dir, shell=True)
            print('call: start python ' + os.getcwd() + '/run_NF.py ' + self.sub_id.text() + ' ' + self.sub_dir)
        elif self.radio_VE2a.isChecked():
            # Call or execute the script for VE2
            #subprocess.call('start python ' + os.getcwd() + '/run_NF_VE2a.py ' + self.sub_id.text() + ' ' + self.sub_dir, shell=True)
            print('call: start python ' + os.getcwd() + '/run_NF_UE.py ' + self.sub_id.text() + ' ' +self.sub_dir + ' -avatar=female' + interp_arg)
            subprocess.call('start python ' + os.getcwd() + '/run_NF_UE.py ' + self.sub_id.text() + ' ' +self.sub_dir + ' -avatar=female' + interp_arg, shell=True)
        elif self.radio_VE2b.isChecked():
            # Call or execute the script for VE2
            #subprocess.call('start python ' + os.getcwd() + '/run_NF_VE2b.py ' + self.sub_id.text() + ' ' + self.sub_dir, shell=True)
            print('call: start python ' + os.getcwd() + '/run_NF_UE.py ' + self.sub_id.text() + ' ' +self.sub_dir + ' -avatar=male' + interp_arg)
            subprocess.call('start python ' + os.getcwd() + '/run_NF_UE.py ' + self.sub_id.text() + ' ' +self.sub_dir + ' -avatar=male' + interp_arg, shell=True)
        else:
            # Handle case where no radio button is selected - should technically never happen
            self.usrMsg1.setStyleSheet("color: red;")
            self.usrMsg1.setText('No feedback modality selected!')
            return
        
        # Disable the run neurofeedback button
        #self.button7.setEnabled(False)

        # Disable the radio buttons
        #self.radio_VE1.setEnabled(False)
        #self.radio_VE2a.setEnabled(False)
        #self.radio_VE2b.setEnabled(False)

        
    @pyqtSlot()
    def on_text_changed(self):
        self.button5.setEnabled(bool(self.ser1.text()) and bool(self.ser2.text()))


    @pyqtSlot()
    def check_conditions(self):
        self.button7.setEnabled(bool(self.radio_VE1.isChecked()) or bool(self.radio_VE2a.isChecked()) or bool(self.radio_VE2b.isChecked()))

    @pyqtSlot()
    def on_image_label_click(self, radio_button):
        radio_button.setChecked(True)

    def save_on_quit(self):
        
        reply = QMessageBox.question(self, 'Message',
            "Do you want to save changes?",QMessageBox.Save| QMessageBox.Discard)

        if reply == QMessageBox.Save:
            sub_id = self.sub_id.text()
            self.rtRSA_obj.save(self.sub_dir)
            if not(self.logger):
                print('rtRSA outputs saved to folder: '+ self.sub_dir)
            else:
                self.logger.info('rtRSA outputs saved to folder: '+ self.sub_dir)
                
            app.quit()
        elif reply == QMessageBox.Discard:
            app.quit()
        
    def create_main_frame(self):
        
        self.main_frame = QWidget()
        
        #------------------- Initialize/load rtRSA object --------------------# 
        
        hbox0 = QHBoxLayout()
        hbox0.setDirection(QBoxLayout.LeftToRight)
        hbox0.setAlignment(Qt.AlignLeft)
        
        # Run multi-echo fitting
        button0 = QPushButton("rtME fit",self)
        button0.setStyleSheet(''' QPushButton {background-color: #696969;
                                              font: 24px;
                                              padding:10px;}
                              
                                  QPushButton:hover {background-color: #595959;} ''')
            
        button0.clicked.connect(self.rtME_fit)
        
        
        subIDLabel = QLabel(self)
        subIDLabel.setText('Subject ID:')
        self.sub_id = QLineEdit(self)
        self.rtRSA_obj = rtRSA_data('') # create an istance for the rtRSA_obj
        self.sub_dir = []
        
        button1 = QPushButton("Create/Load rtRSA object",self)
        button1.clicked.connect(self.initialize_rtRSA_obj)
        
        hbox0.addWidget(subIDLabel)
        hbox0.setSpacing(5)
        hbox0.addWidget(self.sub_id)
        hbox0.addStretch()
        hbox0.addWidget(button1)
        hbox0.addStretch()

        hbox1 = QHBoxLayout()
        hbox1.setDirection(QBoxLayout.LeftToRight)
        
        self.usrMsg1 = QLabel(self)
        self.usrMsg1.setText('')
        
        hbox1.addWidget(self.usrMsg1)
        
        vbox1 = QVBoxLayout()
        vbox1.addLayout(hbox0)
        vbox1.addLayout(hbox1)
        
        hbox = QHBoxLayout()
        hbox.setDirection(QBoxLayout.LeftToRight)
        hbox.addWidget(button0)
        hbox.setSpacing(30)
        hbox.addLayout(vbox1)
        

        group1 = QGroupBox('')
        group1.setLayout(hbox)
    
        
        #------------------------ Extract Contrast Maps ----------------------# 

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
        hbox2.addStretch()
        hbox2.addWidget(ctrLabel)
        hbox2.addWidget(self.ctr)
        hbox2.addStretch()
        hbox2.addWidget(self.button2)
        hbox2.addStretch()
                
        #update functional coords
        self.button3 = QPushButton("Change Functional Coordinates",self)
        self.button3.setEnabled(False) #start with this button disabled
        self.button3.clicked.connect(self.update_functional_coords)
        hbox2.addWidget(self.button3)
        hbox3 = QHBoxLayout()
        hbox3.setDirection(QBoxLayout.LeftToRight) 
                
        self.usrMsg3 = QLabel(self)
        self.usrMsg3.setText('')
        hbox3.addWidget(self.usrMsg3)
        
        vbox2 = QVBoxLayout()
        vbox2.addLayout(hbox2)
        vbox2.addLayout(hbox3)
        group2 = QGroupBox('')
        group2.setLayout(vbox2)
        
        #------------------------- Run Voxels Selection ----------------------# 
        
        
        hbox4 = QHBoxLayout()
        
        hbox4.setDirection(QBoxLayout.LeftToRight)
        self.usrMsg4 = QLabel(self)
        self.usrMsg4.setText('')
        self.button4 = QPushButton("Run Voxels Selection",self)
        self.button4.setEnabled(False) #start with this button disabled
        # for now I only pass the logger to the serachlight module instead of usrMsg4
        self.button4.clicked.connect(lambda: searchlight(self.rtRSA_obj, self.sub_dir, self.logger))
        hbox4.addWidget(self.button4)
        hbox4.addStretch()
        hbox4.addWidget(self.usrMsg4)
        
        vbox3 = QVBoxLayout()
        vbox3.addLayout(hbox4)
        group3 = QGroupBox('')
        group3.setLayout(vbox3)
         
        #----------------------- Extra-session Alignment ---------------------# 

        hbox5 = QHBoxLayout()
        hbox5.setDirection(QBoxLayout.LeftToRight)

        ser1_label = QLabel(self)
        ser1_label.setText('Session1 ref:')
        self.ser1 = QLineEdit(self)
        self.ser1.setValidator(QDoubleValidator(0,100,0))
        self.ser1.setText('')
        ser2_label = QLabel(self)
        ser2_label.setText('Session2 ref:')
        self.ser2 = QLineEdit(self)
        self.ser2.setValidator(QDoubleValidator(0,100,0))
        self.ser2.setText('')
        self.ser1.textChanged.connect(self.on_text_changed)
        self.ser2.textChanged.connect(self.on_text_changed)
        self.button5 = QPushButton("Extra-session Coregistration",self)
        self.button5.setEnabled(False)
        self.button5.clicked.connect(lambda: self.run_extrasession_coreg(self.ser1,self.ser2))
        self.button6 = QPushButton("Extra-session Roi Creation",self)
        self.button6.setEnabled(False) #start with this button disabled
        self.button6.clicked.connect(self.run_extrasession_roi_creation)
        
        
        hbox5.addWidget(ser1_label)
        hbox5.addWidget(self.ser1)
        hbox5.addStretch()
        hbox5.addWidget(ser2_label)
        hbox5.addWidget(self.ser2)
        hbox5.addStretch()
        hbox5.addWidget(self.button5)
        hbox5.addStretch()
        hbox5.addWidget(self.button6)
        hbox5.addStretch()
        
        vbox4 = QVBoxLayout()
        vbox4.addLayout(hbox5)
        group4 = QGroupBox('')
        group4.setLayout(vbox4)

        #-------------------------- Run Neurofeedback ------------------------# 
        
        hbox6 = QHBoxLayout()
        hbox6.setDirection(QBoxLayout.LeftToRight)

        self.radio_VE1 = QRadioButton("VE1 (CSM)")
        self.radio_VE1.setEnabled(False)
        self.radio_VE2a = QRadioButton("VE2 (Hadley)")
        self.radio_VE2a.setEnabled(False)
        self.radio_VE2b = QRadioButton("VE2 (Omar)")
        self.radio_VE2b.setEnabled(False)
        self.interp_checkbox = QCheckBox("interp")
        self.interp_checkbox.setChecked(True)

        # Connect radio buttons to a new slot
        self.radio_VE1.toggled.connect(self.check_conditions)
        self.radio_VE2a.toggled.connect(self.check_conditions)
        self.radio_VE2b.toggled.connect(self.check_conditions)
        
        # Load and set image for VE1
        ve1_image_label = self.ClickableLabel(self)
        ve1_image_label.clicked.connect(lambda: self.on_image_label_click(self.radio_VE1))

        ve1_pixmap = QPixmap('images/GUI/VE1_icon.png')
        ve1_pixmap = ve1_pixmap.scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ve1_image_label.setPixmap(ve1_pixmap)

        # Load and set image for VE2a
        ve2a_image_label = self.ClickableLabel(self)
        ve2a_image_label.clicked.connect(lambda: self.on_image_label_click(self.radio_VE2a))

        ve2a_pixmap = QPixmap('images/GUI/VE2a_icon.png')
        ve2a_pixmap = ve2a_pixmap.scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ve2a_image_label.setPixmap(ve2a_pixmap)

        # Load and set image for VE2b
        ve2b_image_label = self.ClickableLabel(self)
        ve2b_image_label.clicked.connect(lambda: self.on_image_label_click(self.radio_VE2b))

        ve2b_pixmap = QPixmap('images/GUI/VE2b_icon.png')
        ve2b_pixmap = ve2b_pixmap.scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ve2b_image_label.setPixmap(ve2b_pixmap)

        # Add radio buttons for feedback modality selection to the layout
        hbox6.addWidget(ve1_image_label)
        hbox6.addWidget(self.radio_VE1)
        hbox6.addWidget(ve2a_image_label)
        hbox6.addWidget(self.radio_VE2a)
        hbox6.addWidget(ve2b_image_label)
        hbox6.addWidget(self.radio_VE2b)
        hbox6.addWidget(self.interp_checkbox)
        hbox6.addStretch()

        self.button7 = QPushButton("Run Neurofeedback",self)
        self.button7.setEnabled(False) #start with this button disabled
        #self.button7.clicked.connect(lambda: run_NF(self.rtRSA_obj, self.usrMsg4, self.sub_dir))
        self.button7.clicked.connect(self.run_neurofeedback)
        
        hbox6.addStretch()
        hbox6.addWidget(self.button7)
        hbox6.addStretch()
        
        vbox5 = QVBoxLayout()
        vbox5.addLayout(hbox6)
        group5 = QGroupBox('')
        group5.setLayout(vbox5)
        
        #-------------------------- Set Window Layout ------------------------#

        vbox = QVBoxLayout()
        vbox.addWidget(group1)
        vbox.addWidget(group2)
        vbox.addWidget(group3)
        vbox.addWidget(group4)
        vbox.addWidget(group5)

        self.main_frame.setLayout(vbox)  
        self.scrollArea = QScrollArea()
        self.scrollArea.setWidget(self.main_frame)
        self.scrollArea.setWidgetResizable(True)
        self.setCentralWidget(self.scrollArea)
        
        
        #save rtRSA object on closing
        app.aboutToQuit.connect(self.save_on_quit) #Maybe too late, change exit condition to include cancel option!!!

# Style settings

qss = """

QWidget { background: #404040;
} 

QMessageBox{ 
			background: #2a2a2a;
}  
 
QGroupBox{ 
            background-color: #2a2a2a;
            border: 2px solid  #2a2a2a;
}

QPushButton{
            border: 1px solid black;
            border-radius: 2px;
            background-color: #404040;
            font: 12px;
            padding:4px;
            color: #d2d2d5;
}

QPushButton:hover {
    		background-color: #595959;
}

QPushButton:disabled {
    		color: #6e6e6e;
}

QLabel{     font: 12px; 
            color: #d2d2d5;
            background-color: #2a2a2a;
}

QLineEdit{  color: #d2d2d5 ;
            font: 12px;
            background: #640014;
            border: 1px ;  
            padding: 4px;
}

QRadioButton{  
            font: 12px; 
            color: #d2d2d5;
            background-color: #404040; 
}                  
""" 

if __name__ == "__main__":
    app = QApplication([])
    # #set style
    app.setStyleSheet(qss)
    window = Window()
    window.show()
    sys.exit(app.exec())
    

