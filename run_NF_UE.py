# -*- coding: utf-8 -*-
"""
Created on Mon Jan  2 14:08:58 2023

@author: aciarlo@unisa.it
"""

#!/usr/bin/env python
# coding: utf-8

# Constants
HOST = '192.168.2.117'  # Replace with the IP address of the computer running the Unreal Engine script
TCP_PORT_VS = 55455  # Port for the Unreal Engine side
TCP_PORT_EXPY = 55355  # Port for the Unreal Engine side
MQTT_PORT = 1883  # Port is standard for MQTT

# path @UKA
# VS_exec_path = '\"C:/Program Files/VEROSIM 2.0 (Sensors)/Bin/VEROSIMWibu8000VEROSIMFromProviderEncrypted.exe\" -Configuration VRL'
# path @MMI
#VS_exec_path = '\"D:/Program Files/VEROSIM 2.0 (SVR)/Bin/VEROSIMWibu8000VEROSIMFromProviderEncrypted.exe\" -Configuration VRL'
# path @Xuelei
VS_exec_path = '\"D:/software/VEROSIM 2.0 (Sensors)/Bin/VEROSIMWibu8000VEROSIMFromProviderEncrypted.exe\" -Configuration VRL'

# path @UKA
# VS_model_path = ' \"C:/SEE-VR/VEROSIM_Model/SEE-VR_VE2_comm.vme\"'
# path @MMI
#VS_model_path = ' \"F:/APs/SVR/Deployment/VE2/SEE-VR_VE2_comm.vme\"'
# path @Xuelei
VS_model_path = ' \"D:/software/SEE-VR/VEROSIM_Model/SEE-VR_VE2_comm.vme\"'

# path @UKA
# UE_exec_path = 'C:/SEE-VR/TestDeploy_SEE-VR_UE_VE2/Windows/SEE_VR_VE2/Binaries/Win64/SEE_VR_VE2-Win64-Shipping.exe'
# path @MMI
#UE_exec_path = 'F:/APs/SVR/Deployment/VE2/UE/Windows/SEE_VR_VE2/Binaries/Win64/SEE_VR_VE2-Win64-Shipping.exe'
# path @Xuelei
UE_exec_path = 'D:/software/SEE-VR/UE/Windows/SEE_VR_VE2/Binaries/Win64/SEE_VR_VE2-Win64-Shipping.exe'

import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
import math
import time 
import os
from pathlib import Path
from PIL import Image, ImageOps
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from scipy.stats.stats import pearsonr 
from matplotlib.patches import Circle, Wedge, Polygon
import sys
from utils.rtRSA_utils import rtRSA_data

from utils.UE_utils import UEimagePathSender  # Adjusted import path
from utils.UE_utils import UEcorrelationVectorSender  # Adjusted import path

import expyriment
from expyriment import control, design, io, misc, stimuli
from expyriment.misc import constants
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface

import subprocess
import time

SCAN_TRIGGER = misc.constants.K_s

def run_NF(sub_id=None, sub_dir=None, avatar_arg = ' -avatar=female', interp_arg = ' interp'):

    try:
        #get current subject folder from TBV
        try:
            TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555) 
        except:
            print('TBV network plugin is not active!')
            time.sleep(4) # added for debugging
            #exit()
        
        ################################
        ###      start TCP/IP UE     ###
        ################################

        ### start connection here
        UEimage = UEimagePathSender(HOST, TCP_PORT_EXPY)  
        
        
        try:
            #print('Starting VEROSIM:' + VS_exec_path + VS_model_path + ' -Autostart 1')
            #VEROSIM_process = subprocess.Popen(VS_exec_path + VS_model_path + ' -Autostart 1')
            print('Starting VEROSIM:' + VS_exec_path + VS_model_path)
            VEROSIM_process = subprocess.Popen(VS_exec_path + VS_model_path)
            time.sleep(12)
        except:
            print('VEROSIM executable not found!')
            exit()
        
        try:
            argstring = ' ' + avatar_arg + ' -cam_yoffset=0 -server_ip=' + HOST + ' -server_port_vs=' + str(TCP_PORT_VS) + ' -server_port_expy=' + str(TCP_PORT_EXPY) + ' ' + interp_arg + ' -cam_yoffset=0 WinX=1920' + ' -initial_image=H:/projects/rtRSA/RSA_NF_VE2/rtRSA_GUI/images_UE/instructions_UE.png'
            print('Starting UE:' + UE_exec_path + argstring)
            UE_process = subprocess.Popen(UE_exec_path + argstring)
            UEimage.wait_for_first_client()
            print('UE client has connected.')
            #time.sleep(4) # added for debugging
        except: 
            print('UE executable not found!')
            time.sleep(4) # added for debugging
            exit()


        # get TBV target folder 
        tbv_target_folder =  TBV.get_target_folder()[0]


        # load rtRSA object from the input sub_dir

        if sub_id != None and sub_dir != None: #the inputs are passed from the GUI

            rtRSA_obj = rtRSA_data(sub_id)
            rtRSA_obj.load(sub_dir)
            print('loaded rtRSA object from: ', sub_dir) # added for debugging

        else: #the script was run from the terminal with no inputs

            #get path of the rtRSA folder from TBV

            # (assuming /....dicom_folder...../TBVFiles/TargetFolder/)
            idx =[i for i, x in enumerate(tbv_target_folder) if x == '/']
            sub_dir = tbv_target_folder[:idx[-3]]+'/rtRSA_output'

            rtRSA_obj = rtRSA_data('')
            rtRSA_obj.load(sub_dir)
            print('loaded rtRSA object from: ', sub_dir) # added for debugging

       
        #os.chdir(sub_dir)
        
        
        #########################
        ### insert parameters ###
        #########################

        subj_nr = 1                                                              #insert subj number 
        conditions = [TBV.get_project_name()[0]]   #insert condition names 
        angles = [45, 135, 225, 315]                                              #insert at what angle the conditions must be plotted 
        nr_of_circles = 5                                                        #Define nr of circles (= nr of levels)

        ### Extra functions ###
        Rotation = 0  # rotation function (1 = ON; 0 = OFF): if ON, the plot rotates so that the max thermometer is at 90°
        red_dot_presentation = 1  # red dot function (1 = ON; 0 = OFF): if ON, a red dot is plotted on inner circle to indicate relative similarity to neighbouring categories

        ### Paths of folders ###
        Images_folder = os.path.dirname(os.path.realpath(__file__)) + "/images/images_UE"                  #Folder with fixation image + instructions
        
        instructions = os.path.join(Images_folder, "instructions_UE.png")
        fixation = os.path.join(Images_folder, "fixation.png")

        # TODO: Consider adding instructions for every emotion condition

        ### order of conditions ###
        
        block_names = ['Baseline']
        
        ################################
        ###  Read rtRSA properties   ###
        ################################
        
        
        nr_of_cond = len(rtRSA_obj.conditions)
           
        nr_of_voxels = rtRSA_obj.func_coords.size
        
        Conditions = rtRSA_obj.conditions
        
        if len(Conditions) != len(angles):
            raise Exception('ERROR: the number of angles must equal the number of conditions')

        ### load localiser matrix ###

        P = rtRSA_obj.sel_base_patterns
        print('Localiser matrix loaded.') # added for debugging

        ################################
        ###      start TCP/IP UE     ###
        ################################

        ### start connection here
        # UEimage = UEimagePathSender(HOST, TCP_PORT)  
        # UEimage.send_image_path("C:/path/to/image.jpg") to send image path, 
        # UEimage.send_overlay_status("1") to enable overlay, 
        # UEimage.send_overlay_status("0") to disable overlay
        
        UEimage.send_image_path_for_caching(instructions)
        time.sleep(0.1)
        UEimage.send_image_path_for_caching(fixation)
        time.sleep(0.1)
        UEimage.send_image_path_for_caching(os.path.join(Images_folder, "Overlay_Anger.png"))
        time.sleep(0.1)
        UEimage.send_image_path_for_caching(os.path.join(Images_folder, "Overlay_Enthusiasm.png"))
        time.sleep(0.1)
        UEimage.send_image_path_for_caching(os.path.join(Images_folder, "Overlay_Joyfulrelaxation.png"))
        time.sleep(0.1)
        UEimage.send_image_path_for_caching(os.path.join(Images_folder, "Overlay_Sadness.png"))
        time.sleep(0.1)
        
        # enable overlay
        UEimage.send_overlay_status("1")
        
        # send instructions image path
        UEimage.send_image_path(instructions)
        UEimage.send_overlay_status("1")
        time.sleep(0.1)
        
        
        
        ################################
        ###    start MQTT pub UE     ###
        ################################

        ### start connection here
        UEcorrelationVector = UEcorrelationVectorSender(HOST, MQTT_PORT, "/tbv/e_vec4")
        UEcorrelationVector.start()
        UEcorrelationVector.send_correlation_vector(np.zeros([4, 1]) )
        # UEcorrelationVector.send_correlation_vector(R) to send correlation vector

        print('UE connection established.') # added for debugging
        
        # UEcorrelationVector.

        ###############################
        ### START OF THE EXPERIMENT ###
        ###############################
        design.defaults.experiment_background_colour = [216,220,214]

        exp = design.Experiment("RSA emotions")                    #Create a new experiment in expyriment
        control.set_develop_mode(on=False)                                    #comment when running real experiment
        
        
        expyriment.control.defaults.window_mode = True
        expyriment.control.defaults.window_size = [1800,1000]
        expyriment.control.defaults.colour = [0,0,0]
        expyriment.control.defaults.no_frame = True
        control.initialize(exp)                                              #Initialize experiment 

        print('Experiment initialized.') # added for debugging

        control.start()                                           #start experiment
        
        print('Experiment started.') # added for debugging
        
        ### show instructions via UE ###
        
        # enable overlay
        UEimage.send_overlay_status("1")
        
        # send instructions image path
        UEimage.send_image_path(instructions)
        UEimage.send_overlay_status("1")
        
        time.sleep(0.1)

        print('Instructions path: ', instructions) # added for debugging 

        print('Instructions sent to UE. Waiting for trigger ([s]) ...') # added for debugging


        # wait for the first trigger (check if this works at the scanner!!!)
        # exp.keyboard.wait([expyriment.misc.constants.K_s])
        # print('Trigger received (s).') # added for debugging

        ### OR: --- taken from non-UE version --- ###
        #TO DO think about waiting for 5 so that it use dierectly the trigger
        #exp.keyboard.wait([expyriment.misc.constants.K_SPACE])                          #wait for click on space bar to continue
        trigger = exp.keyboard
        trigger.wait(SCAN_TRIGGER)  # Initial scanner sync
        exp.clock.reset_stopwatch() # reset the general clock after the first trigger

        print('[s] key pressed.') # added for debugging

        ### show fixation cross via UE ###
        # send image path
        
        UEimage.send_image_path(fixation)
        UEimage.send_overlay_status("1")

        print('Fixation cross sent to UE.') # added for debugging
        
        ### again, taken from non-UE version ###
        exp.clock.wait(2000)

        ### start of feedback trials ###
        
        timepoints = []
        Max_sim_indices = []
        levels_thermometer = []
        raw_intensities = []
        Block_names = ['Baseline']

        ### useful output
        all_rt_corr = []
        all_rt_patterns = []

        print('Data acquisition started.') # added for debugging
        
        while TBV.get_expected_nr_of_time_points()[0] < 20:
            time.sleep(0.5)


        expected_timepoints = TBV.get_expected_nr_of_time_points()[0]

        nr_of_timepoints = expected_timepoints
        
        print('expected_timepoints: ', expected_timepoints) # added for debugging
        print('Timer reset.') # added for debugging
        
        b = 0                                           #go over each block 
        Block = expyriment.design.Block(name="Block_{}".format(b+1))                #create block in expyriment and add it
        Block.set_factor('condition',  block_names[b])                
        exp.add_block(Block)
        p = 0
        Time = exp.clock.stopwatch_time                                                    #start clock of experiment
        number_of_blocks = 1

        print('Receiving data from TBV (for desired # of timepoints) ...') # added for debugging

        for timepoint in range(expected_timepoints):                                       #go over each time point within one block
        
            while TBV.get_current_time_point()[0] < timepoint+1:

                time.sleep(0.7)
        
            timepoints.append(timepoint+1)  #make list of all timepoints (used in output file)

            current_TBV_cond = TBV.get_current_protocol_condition()[0] -1
            print('current_TBV_cond: ', current_TBV_cond) # added for debugging

            if current_TBV_cond == -1:
                Block_name = 'Baseline'

            else:
                Block_name = conditions[current_TBV_cond]
            
            print('Block_name: ', Block_name) # added for debugging

            if block_names[-1] != Block_name:
                block_names.append(Block_name)
                b += 1                                       #go over each block 
                Block = expyriment.design.Block(name="Block_{}".format(b+1))                #create block in expyriment and add it
                Block.set_factor('condition',  block_names[b])                
                exp.add_block(Block)
                p = 0
                number_of_blocks += 1
            p += 1

            print('p: ', p) # added for debugging

            Block_names.append(Block_name)

            ### manage UE overlay ###

            if Block_name == 'Baseline':

                ### show fixation cross via UE ###
                # send image path
                UEimage.send_image_path(fixation)
                UEimage.send_overlay_status("1")
                
                R_zero = np.zeros([nr_of_cond, 1])
                UEcorrelationVector.send_correlation_vector(R_zero)
                
                trial_presentation = exp.clock.stopwatch_time  # save time
                print('Fixation cross sent to UE.') # added for debugging

            else: # switch UE overlay to "target emotion instruction"
                #UEimage.send_overlay_status("0")
                path_condition = os.path.join(Images_folder, "{}.png".format('Overlay_'+Block_name))
                UEimage.send_image_path(path_condition)
                trial_presentation = exp.clock.stopwatch_time  # save time
                print('Overlay sent to UE.') # added for debugging


        
            ###  Neurofeedback  ###
            #start = time.time()
            #CS_vector = [TBV.get_map_value_of_voxel(current_TBV_cond+1,coord)[0] for coord in rtRSA_obj.sel_func_coords]
            CS_vector = []
            while len(CS_vector) == 0:
                CS_vector = TBV.get_all_map_values_of_roi(0,0)[0];
                time.sleep(0.2)
            all_rt_patterns.append(CS_vector)                      #store all patterns obtained in real-time

            #TBV.get_map_value_of_voxel(current_TBV_cond+1,[0,20,0])[0]
            #print('It took', time.time()-start, 'seconds.')
        
            ### select maximum similarity ###

            R = np.zeros([nr_of_cond, 1])                           #create empty vector that will be filled with correlations between CS and target vectors
            for c in range(nr_of_cond):
                R[c] = pearsonr(CS_vector, P[c].ravel())[0]                 #calculate correlation between CS and target vectors and store these in R
            all_rt_corr.append(R)                                   #store all correlations computed in real-time 

            Max_sim = np.amax(R)                                    #search for largest correlation 
            Max_sim_index = np.argmax(R)                            #find index of largest correlation 
        
            Max_sim_indices.append(Max_sim_index)
        
            ### Correlation values are sent to UE here 
            R_to_send = np.zeros([nr_of_cond, 1])
            new_order = [1, 2, 0, 3] # Define the new order of indices # TODO: clarify indices!
                                     # Given in VE1:  [Anger,Enthusiasm,Joyfulrelaxation,Sadness]   [0,1,2,3]            
                                     # Desired in UE: [Enthusiasm,Joyfulrelaxation,Anger,Sadness] ->[1,2,0,3]
            R_to_send = R[new_order] # Apply the new order
            
            UEcorrelationVector.send_correlation_vector(R_to_send)
            print('Correlation vector sent to UE: ', R_to_send) # added for debugging

            angle_sets = np.zeros([nr_of_cond,nr_of_cond])          #create empty matrix in which each row will be filled with an angle set corresponding to a condition. 
            for i in range(nr_of_cond): 
               a = 90-angles[i]                                    #calculate difference between 90° and the angle of condition
               angle_sets[i] = [x+a for x in angles]               #fill matrix with the 4 'normalized' angle sets (One condition will have a max correlation and it's thermometer will be presented vertically - therefore, it is normalized to 90° 
        
            ### Allow rotation ###
        
            for x in range (nr_of_cond):
                if Rotation == 0:                                   #If rotation is false (0), the angle set that is given in the beginning of this code is selected
                    angles = angles 
                    if Max_sim_index == x:                            
                        max_angle = angles[x]
                        max_vector = P[x]
                if Rotation == 1:                                   #If rotation is true (1), a specific angle set is selected so that the condition with the largest correlation points vertically 
                    if Max_sim_index == x:                          #Depending on what condition has a maximum correlation, a particular angle set is selected              
                        angles = angle_sets[x]                      #In this way, the thermometers will be plotted at the correct -normalized- angles
                        max_angle = angle_sets[x][x]                #The maximum angle will be the Xth value in the Xth row of the array
                        max_vector = P[x]
        
            ### create levels ###
        
            #Space_between_circles = 100/nr_of_circles                                #calculate the space between the circles (= width of the wedge/levels)                    

            #max_angle = angles[Max_sim_index]
            
            #levels = []
            #alpha = 0.6                                                              #insert alpha level to start with (the level will be increased by 0.1 over the levels)
            #a = (100/nr_of_circles)                                                  #determines range of first level (will increase over levels)                                                         
        
            #for x in range(nr_of_circles):                                           #makes sure that intensity is projected on target thermometer for first 3 timepoints 
            #    if p <= 4: 
            #        for i in range(len(angles)):
            #            if Block_name == Conditions[i]:
            #                max_angle = angles[i]
            #    for i in range(len(angles)):
            #        if Block_name == Conditions[i] and Max_sim_index == i:
            #            color_levels = 'darkorange'
            #    Level = Wedge((0, 0), a, max_angle - 5 , max_angle + 5, color = color_levels, alpha = alpha, width = Space_between_circles) #create 5 levels of intensity, with variant opacity
            #    levels.append(Level)
            #    alpha = alpha + 0.1
            #    a = a + Space_between_circles
        
            ### Calculate intensity ###
        
            V1 = CS_vector                                                           # vector V1 = current state  
            V2 = max_vector                                                          # vector V2 = Target state to which the current state is most similar (assuming this is the instructed target state)
        
            length_of_V2 = np.sqrt(np.dot(V2, V2))
            proj_of_V1_on_V2 = (np.dot(V1, V2)/np.dot(V2, V2))*V2                    # Project vector V1 on V2
            a1 = np.sqrt(sum(proj_of_V1_on_V2*proj_of_V1_on_V2))  
            intensity = a1/length_of_V2
        
            #print('intensity: ', intensity)
        
            raw_intensities.append(round(intensity, 2))
        
            level = 0
            ### Display levels on thermometer ### 
        
            if intensity >= 0.2 and intensity < 0.4:                               #if intensity value is between a certain range, that level will be added to the thermometer
                level = 1
            elif intensity >= 0.4 and intensity < 0.6:
                level = 2
            elif intensity >= 0.6 and intensity < 0.8:
                level = 3
            elif intensity >= 0.8 and intensity < 1:
                level = 4
            elif intensity >= 1 and intensity < 1.2:
                level = 5
            elif intensity >= 1.2 and intensity < 1.4:
                level = 6
            elif intensity >= 1.4 and intensity < 1.6:
                level = 7
            elif intensity >= 1.6 and intensity < 1.8:
                level = 8
            elif intensity >= 1.8 and intensity < 2:
                level = 9
            elif intensity >= 2:
                level = 10

            print('level: ', level) # added for debugging
        
            levels_thermometer.append(level)

            
            exp.data_variable_names = ["TBV start","Timepoint", "Timing trial", "Condition"]  #create ouput data file
            exp.data.add([Time,timepoint, trial_presentation, Block.get_factor('condition')]) 
        
            #OUTPUT FILE expyriment: 
            # Time = time from start of TBV
            # timepoint (= nr of volume) - we start from timepoint 2 on 
            # Timing trial = shows at what timing the trial has been presented
            # condition = gives name of condition (e.g. baseline, human faces etc)
        
            if timepoint == (nr_of_timepoints+1):
                break
        
        control.end()

        print('Experiment ended.') # added for debugging
        
        #########################################
        ### Create output file for evaluation ###
        #########################################
        
        block_number = []
        block_nr = []
        
        
        for b in range(number_of_blocks):     #create list of block number (per block)
            block_nr.append(b+1)
        
        #for b in range(number_of_blocks):     #create list of block number (per trial)
        #   for i in range(20):
        #       block_number.append(b)                  
        block_number = np.repeat(block_nr,20) 

        
        correctness = []         
        for i in range((nr_of_timepoints-1)):    #check whether correct thermometer is filled. 1 = correct, 0 = incorrect 
            if Block_names[i] == 'Baseline':
                correctness.append('-1')         #correctness is set to -1 during baseline, cause there's no NF going on 
            elif Block_names[i] == 'Enthusiasm' and Max_sim_indices[i] == 1:
                correctness.append('1')
            elif Block_names[i] == 'Anger' and Max_sim_indices[i] == 0:
                correctness.append('1')
            elif Block_names[i] == 'Sadness' and Max_sim_indices[i] == 3:
                correctness.append('1') 
            elif Block_names[i] == 'Joyfulrelaxation' and Max_sim_indices[i] == 2:
                correctness.append('1')
            else:
                correctness.append('0')
        
        thermometers_per_block = {}
        levels_per_block = {}
        intensities_per_block = {}
        
        thermometer_variances = []
        level_variances = []
        intensity_variances = []
        
        Baseline_thermometer_values = []
        Baseline_level_values = []
        Baseline_intensity_values = []
        
        Sadness_thermometer_values = []
        Sadness_level_values = []
        Sadness_intensity_values = []
        
        Joyfulrelaxation_thermometer_values = []
        Joyfulrelaxation_level_values = []
        Joyfulrelaxation_intensity_values = []
        
        Anger_thermometer_values = []
        Anger_level_values = []
        Anger_intensity_values = []
        
        Enthusiasm_thermometer_values = []
        Enthusiasm_level_values = []
        Enthusiasm_intensity_values = []
        
        correctness_per_block = {}
        Correctness_all_conditions = []
        Thermometers_all_conditions = []
            
        i = 2
        j = 10
        
        #create lots of lists to extract relevant timepoints T4-T11 to calculate thermometer/level/intensity variance per condition 
        for b in range(number_of_blocks):                     
            thermometers_per_block["thermometers_block_" + str(b +1)] = Max_sim_indices[i:j]
            levels_per_block["levels_block_" + str(b+1)] = levels_thermometer[i:j]
            intensities_per_block["intensities_block_" + str(b+1)] = raw_intensities[i:j]
            correctness_per_block["correctness_block_" + str(b+1)] = correctness[i:(j-1)]
        
            thermometer_variance = np.var(thermometers_per_block["thermometers_block_" + str(b+1)])
            level_variance = np.var(levels_per_block["levels_block_" + str(b+1)])
            intensity_variance = np.var(intensities_per_block["intensities_block_" + str(b+1)])
            
            thermometer_variances.append(round(thermometer_variance, 2))
            level_variances.append(round(level_variance, 2))
            intensity_variances.append(round(intensity_variance, 2))
        
        
            if block_names[b] == 'Baseline': 
                Baseline_thermometer_values.extend(thermometers_per_block["thermometers_block_" + str(b+1)])
                Baseline_level_values.extend(levels_per_block["levels_block_" + str(b+1)])
                Baseline_intensity_values.extend(intensities_per_block["intensities_block_" + str(b+1)])
                
            elif block_names[b] == 'Sadness': 
                Sadness_thermometer_values.extend(thermometers_per_block["thermometers_block_" + str(b+1)])
                Sadness_level_values.extend(levels_per_block["levels_block_" + str(b+1)])
                Sadness_intensity_values.extend(intensities_per_block["intensities_block_" + str(b+1)])
                Correctness_all_conditions.append(correctness_per_block["correctness_block_" + str(b+1)])
                Thermometers_all_conditions.append(thermometers_per_block["thermometers_block_" + str(b+1)])
        
            elif block_names[b] == 'Joyfulrelaxation': 
                Joyfulrelaxation_thermometer_values.extend(thermometers_per_block["thermometers_block_" + str(b+1)])
                Joyfulrelaxation_level_values.extend(levels_per_block["levels_block_" + str(b+1)])
                Joyfulrelaxation_intensity_values.extend(intensities_per_block["intensities_block_" + str(b+1)])
                Correctness_all_conditions.append(correctness_per_block["correctness_block_" + str(b+1)])
                Thermometers_all_conditions.append(thermometers_per_block["thermometers_block_" + str(b+1)])
        
            elif block_names[b] == 'Enthusiasm': 
                Enthusiasm_thermometer_values.extend(thermometers_per_block["thermometers_block_" + str(b+1)])
                Enthusiasm_level_values.extend(levels_per_block["levels_block_" + str(b+1)])
                Enthusiasm_intensity_values.extend(intensities_per_block["intensities_block_" + str(b+1)])
                Correctness_all_conditions.append(correctness_per_block["correctness_block_" + str(b+1)])
                Thermometers_all_conditions.append(thermometers_per_block["thermometers_block_" + str(b+1)])
        
        
            elif block_names[b] == 'Anger': 
                Anger_thermometer_values.extend(thermometers_per_block["thermometers_block_" + str(b+1)])
                Anger_level_values.extend(levels_per_block["levels_block_" + str(b+1)])
                Anger_intensity_values.extend(intensities_per_block["intensities_block_" + str(b+1)])    
                Correctness_all_conditions.append(correctness_per_block["correctness_block_" + str(b+1)])
                Thermometers_all_conditions.append(thermometers_per_block["thermometers_block_" + str(b+1)])
        
        
            i = i + 10
            j = j + 10
        
        switches_correctness = 0 
        switches_thermometers = 0
        
        # calculate number of switches of correctness values and thermometers values 
        
        for list in Correctness_all_conditions: 
            for s in range((len(list))): 
                if s >=1 and s < ((len(list))-1):
                    if list[s-1] != list[s]:
                        switches_correctness = switches_correctness + 1
                        if list[s-1] == list[s+1]:
                            switches_correctness = switches_correctness - 1
                if s == len(list): 
                    if list[s-1] != list[s]: 
                        switches_correctness = switches_correctness + 1
        
        for list in Thermometers_all_conditions:
            for s in range((len(list))): 
                if s >= 1 and s < ((len(list))-1):
                    if list[s-1] != list[s]:
                        switches_thermometers = switches_thermometers + 1 
                        if list[s-1] == list[s+1]:
                            switches_thermometers = switches_thermometers - 1
                if s == len(list): 
                    if list[s-1] != list[s]: 
                        switches_thermometers = switches_thermometers + 1
        
        #calculate variances of the lists created above 
        
        Baseline_thermometer_variance = round(np.var(Baseline_thermometer_values), 3)
        Baseline_level_variance = round(np.var(Baseline_level_values), 3)
        Baseline_intensity_variance = round(np.var(Baseline_intensity_values), 3)
        
        Enthusiasm_thermometer_variance = round(np.var(Enthusiasm_thermometer_values), 3)
        Enthusiasm_level_variance = round(np.var(Enthusiasm_level_values), 3)
        Enthusiasm_intensity_variance = round(np.var(Enthusiasm_intensity_values), 3)
        
        Anger_thermometer_variance = round(np.var(Anger_thermometer_values), 3)
        Anger_level_variance = round(np.var(Anger_level_values), 3)
        Anger_intensity_variance = round(np.var(Anger_intensity_values), 3)
        
        Sadness_thermometer_variance = round(np.var(Sadness_thermometer_values), 3)
        Sadness_level_variance = round(np.var(Sadness_level_values), 3)
        Sadness_intensity_variance = round(np.var(Sadness_intensity_values), 3)
        
        Joyfulrelaxation_thermometer_variance = round(np.var(Joyfulrelaxation_thermometer_values), 3)
        Joyfulrelaxation_level_variance = round(np.var(Joyfulrelaxation_level_values), 3)
        Joyfulrelaxation_intensity_variance = round(np.var(Joyfulrelaxation_intensity_values), 3)
        
        #create output file with all information 
        os.chdir(tbv_target_folder)
        print('Saving output to file: '+ conditions[0]+'_output.txt')
        
        with open(conditions[0]+'_output.txt', 'w') as f:
            print("Number of timepoints: ", nr_of_timepoints, file = f)
            print("Thermometer_switches: ", switches_thermometers, file = f)
            print("Correctness_switches: ", switches_correctness, file = f)
          
            print("\nBlock      variance_T   variance_L  variance_I", file = f)
            for w, x, y, z in zip(block_nr, thermometer_variances, level_variances, intensity_variances):
                print('{:<12d}{:<12.2f}{:<12.2f}{:<12.2f}'.format(w, x, y, z), file = f)
                
            print('\nBaseline_thermometer_variance:   {:>8.3f}'.format(Baseline_thermometer_variance), file = f)
            print('Baseline_level_variance:         {:>8.3f}'.format(Baseline_level_variance), file = f)
            print('Baseline_intensity_variance:     {:>8.3f}'.format(Baseline_intensity_variance), file = f)
        
            print("\nEnthusiasm_thermometer_variance: {:<8.3f}".format(Enthusiasm_thermometer_variance), file = f)
            print("Enthusiasm_level_variance:       {:<8.3f}".format(Enthusiasm_level_variance), file = f)
            print("Enthusiasm_intensity_variance:   {:<8.3f}".format(Enthusiasm_intensity_variance), file = f)
        
            print("\nAnger_thermometer_variance:{:<8.3f}".format(Anger_thermometer_variance), file = f)
            print("Anger_level_variance:     {:<8.3f}".format(Anger_level_variance), file = f)
            print("Anger_intensity_variance:  {:<8.3f}".format(Anger_intensity_variance), file = f)
            
            print("\nSadness_thermometer_variance:     {:<8.3f}".format(Sadness_thermometer_variance), file = f)
            print("Sadness_level_variance:           {:<8.3f}".format(Sadness_level_variance), file = f)
            print("Sadness_intensity_variance:       {:<8.3f}".format(Sadness_intensity_variance), file = f)
            
            print("\nJoyfulrelaxation_thermometer_variance:     {:<8.3f}".format(Joyfulrelaxation_thermometer_variance), file = f)
            print("Joyfulrelaxation_level_variance:           {:<8.3f}".format(Joyfulrelaxation_level_variance), file = f)
            print("Joyfulrelaxation_intensity_variance:       {:<8.3f}".format(Joyfulrelaxation_intensity_variance), file = f)
            
            print("\nBlock   Condition        Timepoint   Thermometer   Level     Intensity      Correctness", file = f)
            for a,b,c,d,e,k,l in zip(block_number, Block_names, timepoints, Max_sim_indices, levels_thermometer, raw_intensities, correctness):
                print('{:<8d}{:<18s}{:<12d}{:<14d}{:<10d}{:<14.3f}{:<10s}'.format(a, b, c, d, e, k, l), file = f)
        
        f.close()
        
        print('Saving output to file: all_rt_correlations.txt')
        np.savetxt('all_rt_correlations.txt', np.hstack(all_rt_corr).T)

        print('Saving output to file: all_rt_patterns.txt')
        np.savetxt('all_rt_patterns.txt', np.array(all_rt_patterns).T)

        UEcorrelationVector.send_correlation_vector(np.zeros([4, 1]) )

        print('Done.')
        
    
    except Exception as e:
        print(str(e))

    VEROSIM_process.kill()
    UE_process.kill()

    print('\nPress Enter to exit...') 
    input()
    #except e:
    #    disp(str(e))



if __name__ == '__main__':
#    if len(sys.argv)>2:
#        run_NF(sys.argv[1], sys.argv[2], sys.argv[3]) #from the gui
#    else:
#        run_NF() #from the terminal
    if len(sys.argv)>2:
        args = sys.argv
        for arg in args:
            print(arg)
            
        time.sleep(2)
        run_NF(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]) #from the gui
        
    else:
        print("len(sys.argv)<=2")
        time.sleep(10)
        run_NF() #from the terminal
