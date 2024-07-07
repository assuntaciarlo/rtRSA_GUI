# -*- coding: utf-8 -*-
"""
Created on Mon Jan  2 14:08:58 2023

@author: aciarlo@unisa.it
"""

#!/usr/bin/env python
# coding: utf-8

# Following explanation copied from an updated version of "run_NF.py" with the CSM
"""
This script is used to run the neurofeedback experiment. It is based on the rtRSA script, but adapted to run in real-time.
It is structured as follows:
- First, the parameters of the experiment are defined (e.g. number of task_condition, number of timepoints, number of voxels etc)
- Then, the experiment is started.
- The script will wait for the first timepoint to be received from TBV.
- Then, it will start generating the semantic maps and present them to the participant.
- The script will wait for the next timepoint to be received from TBV.
- It will then generate the next semantic map and present it to the participant.
- This will continue until the end of the experiment.

The script will also create an output file with the following information:
- Time: time from start of experiment
- timepoint (= nr of volume) - we start from timepoint 2 on
- Timing trial = shows at what timing the trial has been presented
- condition = gives name of condition (e.g. baseline, human faces etc)
- correctness = shows whether the correct thermometer has been filled (1 = correct, 0 = incorrect)
- intensity = shows the intensity value of the current state
- level = shows the level of the current state
- thermometer = shows the thermometer of the current state
- max_sim_index = shows the index of the condition with the highest similarity to the current state
- max_sim = shows the highest similarity value of the current state
- raw_intensities = shows the raw intensity values of the current state
- all_rt_corr = shows all correlations computed in real-time
- all_rt_patterns = shows all patterns obtained in real-time

The semantic maps are saved as figures in a folder called 'NF_images' in the TBV feedback folder.

The script can be run from the terminal with the following command:
python run_NF.py <sub_id> <sub_dir>
where <sub_id> is the subject number and <sub_dir> is the path to the rtRSA folder of the subject.

The script can also be run from the GUI. In this case, the inputs are passed from the GUI to the script.

The script requires the following inputs from TBV:
- current_time_point
- current_protocol_condition
- expected_nr_of_time_points
- project_name
- target_folder

The script requires the following inputs from the GUI:
- suject id
- subject directory


"""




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
import logging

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
            argstring = ' ' + avatar_arg + ' -cam_yoffset=0 -server_ip=' + HOST + ' -server_port_vs=' + str(TCP_PORT_VS) + ' -server_port_expy=' + str(TCP_PORT_EXPY) + ' ' + interp_arg + ' -cam_yoffset=0 WinX=1920' + ' -initial_image=E:/OneDrive/projects/2_RSANF/RSANF_VE2/rtRSA_GUI/images/images_UE/instructions_UE.png'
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
            sub_id = rtRSA_obj.name

       
        #os.chdir(sub_dir)
        
        
        #########################
        ### insert parameters ###
        #########################

        subj_nr = 1                                                              #insert subj number 
        task_condition =TBV.get_project_name()[0].split('_')[0]
        conditions = [TBV.get_project_name()[0]]   #insert condition names 
        angles = [45, 135, 225, 315]                                              #insert at what angle the conditions must be plotted 
        nr_of_circles = 5                                                        #Define nr of circles (= nr of levels)

        ### Extra functions ###
        Rotation = 0  # rotation function (1 = ON; 0 = OFF): if ON, the plot rotates so that the max thermometer is at 90°
        red_dot_presentation = 1  # red dot function (1 = ON; 0 = OFF): if ON, a red dot is plotted on inner circle to indicate relative similarity to neighbouring categories

        ### Paths of folders ###
        Images_folder = os.path.dirname(os.path.realpath(__file__)) + "/images/images_UE"                  #Folder with fixation image + instructions
		# It might make sense to record the video feedback here, but a replay 
		# will yield the same feedback "anyway", if the stimulus needs to be revisited
		
        
        instructions = os.path.join(Images_folder, "instructions_UE.png")
        fixation = os.path.join(Images_folder, "fixation.png")
        ### condition timings ###
        NR_BLOCKS = 10

        # define onset and offsets for each condition
        task_duration, baseline_duration = 20, 20
        init_baseline = 40

        end_stimuli = (task_duration + baseline_duration)*NR_BLOCKS + init_baseline  # init_baseline + 20*10task + 20*10baseline
        baselines_onset = np.concatenate(([1],np.arange(init_baseline+task_duration+1,end_stimuli,40)))

        task_onset = np.arange(init_baseline+1,end_stimuli-20,40)

        feedback_onset = []

        FB_INITIAL_SHIFT = 5
        FB_LAG = 3
        NR_FB = 6

        for onset in task_onset:

            feedback_onset.append(onset + FB_INITIAL_SHIFT -1)
            for i in range(NR_FB-1):
                feedback_onset.append(onset + FB_INITIAL_SHIFT + FB_LAG*(i+1) -1)

                
        print('Number of task blocks: ', NR_BLOCKS)
        print('Baseline onset: ', baselines_onset)
        print('Task onsets: ', task_onset)

        print('Number of feedback points: ', len(feedback_onset))
        print('Feedback_timings: ', feedback_onset)

        # TODO: Consider adding instructions for every emotion condition

        ### order of conditions ###
        
        block_names = ['Baseline']
        
        ################################
        ###   Read localiser data    ###
        ################################
        
        
        nr_of_cond = len(rtRSA_obj.conditions)
           
        nr_of_voxels = rtRSA_obj.func_coords.size
        
        Conditions = rtRSA_obj.conditions
        
        if len(Conditions) != len(angles):
            raise Exception('ERROR: the number of angles must equal the number of conditions')

        ### get localizer patterns ###
        base_patterns= rtRSA_obj.sel_base_patterns
        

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
        exp.set_log_level(0)

        control.set_develop_mode(on=False)                                    #comment when running real experiment
        control.defaults.event_logging = 0 # use custome logging file instead
        io.DataFile.logging = False
        

        # define logging file for timings 
        # update it incrementally so that if there's a problem and the script crashes
        # Save a log file and set level for msg to be received


        #OUTPUT TIMING FILE: 
        # TBV_start_time = time start of TBV (relative to first scanner trigger)
        # timepoint = volume index (starting from 1) 
        # (trial_presentation - TBV_start_time) = shows at what time the trial has been presented (relative to first scanner trigger)
        # condition = gives name of condition (e.g. baseline, emotion)
        timestr = time.strftime("%Y%m%d-%H%M%S") # add time and date to the log file to avoid overwriting
    
        logging.basicConfig(filename = f'{tbv_target_folder}/Timing_{timestr}.log', 
                                level=logging.INFO,
                                filemode = 'w',
                                format ='%(message)s')
        # log feedback time points
        logging.info('Feedback timepoints:\n')
        logging.info(feedback_onset)
        logging.info('TBV start time    Timepoint    Timing    Condition\n')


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
        #exp.clock.wait(2000)

        ### start of feedback trials ###
        
        timepoints = []
        Max_sim_indices = []
        levels_thermometer = []
        raw_intensities = []
        Block_names = []  
        target_sim = []      
        block_names = ['Baseline']
        Block_name = 'Baseline'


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
        
        b = 0 # task block count 
        task_block_number = [] # accumulate task block 
        TBV_start_time = exp.clock.stopwatch_time/1000                                                    # register start of the experiment in TBV releative to the scanner start
        Block = expyriment.design.Block(name="Block_{}".format(b+1))                #create block in expyriment and add it
        Block.set_factor('condition',  block_names[b])                
        exp.add_block(Block)
        p = 0
        Time = exp.clock.stopwatch_time                                                    #start clock of experiment
        number_of_blocks = 1
        timepoint=1

        print('Receiving data from TBV (for desired # of timepoints) ...') # added for debugging

        while timepoint <= nr_of_timepoints:                                       #go over each time point within one block
        
            while TBV.get_current_time_point()[0] < timepoint:
                #print(TBV.get_current_time_point()[0])
                time.sleep(0.01)
            tbv_timepoint = TBV.get_current_time_point()[0]
            

            if block_names[-1] != Block_name:
                block_names.append(Block_name)
                if Block_name != 'Baseline':
                    b += 1
                number_of_blocks += 1
                                                  

            if tbv_timepoint in baselines_onset:

                current_TBV_cond = -1
                Block_name = 'Baseline'

                print('Block_name: ', Block_name) # added for debugging

				### show fixation cross via UE (Baseline, no target emotion) ###
                # send image path
                UEimage.send_image_path(fixation)
                UEimage.send_overlay_status("1")
                
                R_zero = np.zeros([nr_of_cond, 1])
                UEcorrelationVector.send_correlation_vector(R_zero)

                
            elif tbv_timepoint in task_onset:
                current_TBV_cond = 0
                Block_name = task_condition

                print('Block_name: ', Block_name) # added for debugging

                ### show target emotion via icon in UE ###
                # send image path
                #UEimage.send_overlay_status("0")
                path_condition = os.path.join(Images_folder, "{}.png".format('Overlay_'+Block_name))
                UEimage.send_image_path(path_condition)
                trial_presentation = exp.clock.stopwatch_time  # save time
                print('Overlay sent to UE.') # added for debugging


            elif tbv_timepoint in feedback_onset: # those are the time points for feedback computation

                tic = time.perf_counter()                                                     #start of time needed to generate semantic map 

                ### manage UE overlay ###

                ###  Neurofeedback  ###
	            #start = time.time()
	            #CS_vector = [TBV.get_map_value_of_voxel(current_TBV_cond+1,coord)[0] for coord in rtRSA_obj.sel_func_coords]
                CS_vector = []
                while len(CS_vector) == 0:
                    CS_vector = TBV.get_all_map_values_of_roi(0,0)[0];
	                #time.sleep(0.2)
                all_rt_patterns.append(CS_vector)                      #store all patterns obtained in real-time
	
	            #TBV.get_map_value_of_voxel(current_TBV_cond+1,[0,20,0])[0]
	            #print('It took', time.time()-start, 'seconds.')
	        
	            ### select maximum similarity ###
	
                R = np.zeros([nr_of_cond, 1])                           #create empty vector that will be filled with correlations between CS and target vectors
                for c in range(nr_of_cond):
                    R[c] = pearsonr(CS_vector, P[c].ravel())[0]                 #calculate correlation between CS and target vectors and store these in R
                all_rt_corr.append(R)                                   #store all correlations computed in real-time 

                print('Correlations: ', R)

                Max_sim = np.amax(R)                                    #search for largest correlation 
                Max_sim_index = np.argmax(R)                            #find index of largest correlation 

                Max_sim_indices.append(Max_sim_index)
                target_sim.append(Max_sim)

                ### Correlation values are sent to UE here 
                R_to_send = np.zeros([nr_of_cond, 1])
                new_order = [1, 2, 0, 3] # Define the new order of indices # TODO: clarify indices!
                                            # Given in VE1:  [Anger,Enthusiasm,Joyfulrelaxation,Sadness]   [0,1,2,3]            
                                            # Desired in UE: [Enthusiasm,Joyfulrelaxation,Anger,Sadness] ->[1,2,0,3]
                R_to_send = R[new_order] # Apply the new order

                # potentially "increase sensitivity" here by applying a small transformation
                # function to the values in R_to_send

                UEcorrelationVector.send_correlation_vector(R_to_send)
                print('Correlation vector sent to UE: ', R_to_send) # added for debugging

                toc = time.perf_counter()                               #end of time needed to generate semantic map 
                print(f"This semantic map has been created in {toc - tic:0.4f} seconds")
                
                task_block_number.append(b)
                timepoints.append(tbv_timepoint)  #make list of all timepoints (used in output file) in volumes for the feedback presentation

            trial_presentation = exp.clock.stopwatch_time/1000                                 #save at what time the trial starts                                                           
            Block_names.append(Block_name)

            print(f'TBV Current Time Point: {tbv_timepoint}, Condition: {Block_names[-1]}')   # debugging

            if tbv_timepoint != timepoint: #some time points where missing

                for missing_t in range(timepoint,tbv_timepoint):
                    print(f'Missed Time Point: {missing_t}, Condition: {Block_names[-1]}') 
                    logging.info(f'{TBV_start_time:.2f}     {missing_t}     {(trial_presentation - TBV_start_time):.2f}   {Block_names[-1]}') 
                timepoint = tbv_timepoint      

            print(f'TBV Current Time Point: {tbv_timepoint}, Condition: {Block_names[-1]}')         

            
            logging.info(f'{TBV_start_time:.2f}     {tbv_timepoint}     {(trial_presentation - TBV_start_time):.2f}   {Block_names[-1]}') 
            timepoint += 1

     
        control.end()
            
        #########################################
        ### Create output file for evaluation ###
        #########################################
        
        # create output only from the registered FB time points
        
        
        correctness = []  
        max_corr_emo = []
       
        for i in range(len(Max_sim_indices)):    #check whether correct thermometer is filled. 1 = correct, 0 = incorrect 

            if task_condition == 'Enthusiasm' and Max_sim_indices[i] == 1:
                correctness.append('1')
            elif task_condition == 'Anger' and Max_sim_indices[i] == 0:
                correctness.append('1')
            elif task_condition == 'Sadness' and Max_sim_indices[i] == 3:
                correctness.append('1') 
            elif task_condition == 'Joyfulrelaxation' and Max_sim_indices[i] == 2:
                correctness.append('1')
            else:
                correctness.append('0')

            max_corr_emo.append(Conditions[Max_sim_indices[i]])

        
        
        #create output file with all information 
        os.chdir(tbv_target_folder)
        print('Saving output to file: '+ task_condition+'_output.txt')
        
        with open(task_condition+'_output.txt', 'w') as f:               
 
            print("\nTaskBlock   Condition        Timepoint   ThermometerLevel     Intensity   MaxCorrelation   Correctness  MaxCorrEmo", file = f)
            for a,b,c,d,e,k,l,m,n in zip(task_block_number, [task_condition]*len(task_block_number), timepoints, Max_sim_indices, levels_thermometer, raw_intensities, target_sim, correctness, max_corr_emo):
                print('{:<8d}{:<18s}{:<12d}{:<14d}{:<10d}{:<14.3f}{:<14.3f}{:<10s}{:<10s}'.format(a, b, c, d, e, k, l, m, n), file = f)
        
        f.close()

        print(len(timepoints))
        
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
