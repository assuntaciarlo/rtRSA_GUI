# -*- coding: utf-8 -*-
"""
Created on Mon Jan  2 14:08:58 2023

@author: aciarlo@unisa.it
"""

#!/usr/bin/env python
# coding: utf-8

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

import expyriment
from expyriment import control, design, io, misc, stimuli
from expyriment.misc import constants
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface

SCAN_TRIGGER = misc.constants.K_s


def run_NF(sub_id=None, sub_dir=None):

    try:


        #########################
        ### Load rtRSA Object ###
        #########################

        # get current subject folder from TBV
        try:
            TBV = tbvnetworkinterface.TbvNetworkInterface('localhost',55555)
        except:
            print('TBV network plugin is not active!')
            exit()


        # get TBV target folder 
        tbv_target_folder =  TBV.get_target_folder()[0]


        # load rtRSA object from the input sub_dir

        if sub_id != None and sub_dir != None: #the inputs are passed from the gui

            rtRSA_obj = rtRSA_data(sub_id)
            rtRSA_obj.load(sub_dir)

        else: #the script was run from the terminal with no inputs

            #get path of the rtRSA folder from TBV

            # (assuming /....dicom_folder...../TBVFiles/TargetFolder/)
            idx =[i for i, x in enumerate(tbv_target_folder) if x == '/']
            sub_dir = tbv_target_folder[:idx[-3]]+'/rtRSA_output'

            rtRSA_obj = rtRSA_data('')
            rtRSA_obj.load(sub_dir)

            sub_id = rtRSA_obj.name

       
        #os.chdir(sub_dir)
    
        
        #########################
        ### insert parameters ###
        #########################
        
                                                                      #insert subj number 
        # assumes that the project name is Emotion_runType
        task_condition =TBV.get_project_name()[0].split('_')[0]   #insert condition names 
        angles = [45, 135, 225, 315]                                              #insert at what angle the task_condition must be plotted 
        nr_of_circles = 5                                                        #Define nr of circles (= nr of levels)
        
        ### Extra functions ### 
        Rotation = 0                                                             #rotation function (1 = ON; 0 = OFF): if ON, the plot rotates so that the max thermometer is at 90°
        red_dot_presentation = 1                                                 #red dot function (1 = ON; 0 = OFF): if ON, a red dot is plotted on inner circle to indicate relative similarity to neighbouring categories 
        
        ### Paths of folders ###
        Images_folder = os.path.dirname(os.path.realpath(__file__)) + "\\images"                  #Folder with thermometer labels + instructions
        
        #folder where the feedbak images will be stored
        Map_folder =  tbv_target_folder + '/NF_images'
        os.makedirs(Map_folder, exist_ok=True)
        
       

        ### condition timings ###
        NR_BLOCKS = 10

        # define onset and offsets for each condition
        task_duration, baseline_duration = 20, 20
        init_baseline = 20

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
        



        ####################################
        ### Create first baseline figure ###
        ####################################

        t = time.perf_counter()

        fig, ax = plt.subplots(1, figsize=(20, 20))             #create figure 
        fig.patch.set_facecolor('xkcd:light gray')
        ax.set_aspect(1)
        plt.axis('off')                                         #remove axis
    
        for i in range(nr_of_circles):
            radius = (100/nr_of_circles)*(i+1)                  #ensure to have equal distance between circles - independent of nr of circles
            circle = plt.Circle((0, 0), radius, fill = False)   #create circle
            ax.add_patch(circle)                                #add circle to figure
    
        plt.xlim(-200, 200)                                     #define borders of grid
        plt.ylim(-200, 200)
    
        ### plot thermometer border ###
    
        for i in range(len(angles)):  
            angle = angles[i]  
            endy = 115 * math.sin(math.radians(angle))                      #find endpoint 1 (y coordinate) to plot mental state image 
            endx = 115 * math.cos(math.radians(angle))                      #find enpoint 2 (x coordinate) to plot mental state image 
    
            Line_1_y = 100 * math.sin(math.radians(angle + 5))              #find endpoints of line 1: angle + 5 degrees  
            Line_1_x = 100 * math.cos(math.radians(angle + 5))
            Line_2_y = 100 * math.sin(math.radians(angle - 5))              #find endpoints of line 2: angle - 5 degrees 
            Line_2_x = 100 * math.cos(math.radians(angle - 5))
    
            ax.plot([0, Line_1_x], [0, Line_1_y], color = 'black')          #plot the two lines - from origin of the circle to the endpoints. 
            ax.plot([0, Line_2_x], [0, Line_2_y], color = 'black')   
    
            ### add images to the thermometers ###
    
            
            path1 = os.path.join(Images_folder, "icons/{}.png".format('_'+Conditions[i]+'_'))  #define path of thermometer labels
            
    
            image = plt.imread(path1)                                                   #read image that is used as marker
            im = OffsetImage(image, zoom=12/100)
            im.image.axes = ax
            ab = AnnotationBbox(im, (endx,endy), frameon=False, pad=0.0,)               #plot image at the correct coordinates (endx, endy)
            ax.add_artist(ab)
    
    
            Thermometer_background = Wedge((0, 0), 100, angle-5 , angle + 5, color = 'gray', alpha = 0.15) #create wedge to make 'thermometer' gray-ish
            ax.add_patch(Thermometer_background)

        fig.savefig(os.path.join(Map_folder, "map_subj_{}_baseline.png".format(sub_id)))   #save semantic map as figure to load in expyriment and show it to the participant
        
        fig.clear()
        plt.close('all')

        print('Time to create and save the baseline image: ', time.perf_counter() - t)



        ##############################################
        ### Create instance for the Feedback image ###
        ##############################################


        ### create semantic map ###
        
        fig, ax = plt.subplots(1, figsize=(20, 20))             #create figure 
        fig.patch.set_facecolor('xkcd:light gray')
        ax.set_aspect(1)
        plt.axis('off')                                         #remove axis
    
        for i in range(nr_of_circles):
            radius = (100/nr_of_circles)*(i+1)                  #ensure to have equal distance between circles - independent of nr of circles
            circle = plt.Circle((0, 0), radius, fill = False)   #create circle
            ax.add_patch(circle)                                #add circle to figure
    
        plt.xlim(-200, 200)                                     #define borders of grid
        plt.ylim(-200, 200)
    
        ### plot thermometer border ###
    
        for i in range(len(angles)):  
            angle = angles[i]  
            endy = 115 * math.sin(math.radians(angle))                      #find endpoint 1 (y coordinate) to plot mental state image 
            endx = 115 * math.cos(math.radians(angle))                      #find enpoint 2 (x coordinate) to plot mental state image 
    
            Line_1_y = 100 * math.sin(math.radians(angle + 5))              #find endpoints of line 1: angle + 5 degrees  
            Line_1_x = 100 * math.cos(math.radians(angle + 5))
            Line_2_y = 100 * math.sin(math.radians(angle - 5))              #find endpoints of line 2: angle - 5 degrees 
            Line_2_x = 100 * math.cos(math.radians(angle - 5))
    
            ax.plot([0, Line_1_x], [0, Line_1_y], color = 'black')          #plot the two lines - from origin of the circle to the endpoints. 
            ax.plot([0, Line_2_x], [0, Line_2_y], color = 'black')   
    
        ### add images to the thermometers ###
    
            
            path1 = os.path.join(Images_folder, "icons/{}.png".format('_'+Conditions[i]+'_'))  #define path of thermometer labels        
    

            if Conditions[i] == task_condition:                                                      # load the coloured icon for the task condition   
                path1 = os.path.join(Images_folder, "icons/{}.png".format('_'+Conditions[i]+'C_'))  #define path of thermometer labels
        
            image = plt.imread(path1)                                                   #read image that is used as marker
            im = OffsetImage(image, zoom=12/100)
            im.image.axes = ax
            ab = AnnotationBbox(im, (endx,endy), frameon=False, pad=0.0,)               #plot image at the correct coordinates (endx, endy)
            ax.add_artist(ab)
    
    
            Thermometer_background = Wedge((0, 0), 100, angle-5 , angle + 5, color = 'gray', alpha = 0.15) #create wedge to make 'thermometer' gray-ish
            ax.add_patch(Thermometer_background)

        fig.savefig(os.path.join(Map_folder, "map_subj_{}_task.png".format(sub_id)))   #save semantic map as figure to load in expyriment and show it to the participant

            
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
        expyriment.control.defaults.window_size = [1920,1080]
        expyriment.control.defaults.colour = [0,0,0]
        expyriment.control.defaults.no_frame = True
        control.initialize(exp)                                              #Initialize experiment 
        control.start()                                           #start experiment
        
        
        instruction_screen = os.path.join(Images_folder, "Instruction_images.png")
        
        
        ### show instruction and fixation ###
        
        instruction = expyriment.stimuli.Picture(instruction_screen)                    #show instruction                             
        instruction.present()
                         
        ###  wait for the first scanner trigger
        trigger = exp.keyboard
        trigger.wait(SCAN_TRIGGER)  # Initial scanner sync
        exp.clock.reset_stopwatch() # reset the general clock after the first trigger


        #present baseline first
        semantic_map = os.path.join(Map_folder, "map_subj_{}_baseline.png".format(sub_id))
        t = time.perf_counter()
        stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
        stim.present() 
        print('Time to present an image: ', time.perf_counter()-t)
        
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

        
        while TBV.get_expected_nr_of_time_points()[0] < 20:
            time.sleep(0.5)


        nr_of_timepoints = TBV.get_expected_nr_of_time_points()[0]

        print(f'\nTBV expected number of time points: {nr_of_timepoints}\n')

        
        b = 0 # task block count
        task_block_number = [] # accumulate task block ID                                 
        TBV_start_time = exp.clock.stopwatch_time/1000                                                    # register start of the experiment in TBV releative to the scanner start
        number_of_blocks = 1
        current_TBV_cond = -1
        timepoint=1
        trial_presentation = -1 # this variable logs the time of the semantic map presentation relative to the first trigger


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

                #load the baseline figure
                semantic_map = os.path.join(Map_folder, "map_subj_{}_baseline.png".format(sub_id)) #plot baseline figure
                stim = expyriment.stimuli.Picture(semantic_map)                                                                        
                stim.present() 

                
            elif tbv_timepoint in task_onset:
                current_TBV_cond = 0
                Block_name = task_condition

                # show semantic map highlighting the target emotion
                semantic_map = os.path.join(Map_folder, "map_subj_{}_task.png".format(sub_id))
                stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
                stim.present() 


            elif tbv_timepoint in feedback_onset: # those are the time points for feedback computation

                tic = time.perf_counter()                                                     #start of time needed to generate semantic map 


                 ###  Feedback computation ###


                #start = time.time()
                #CS_vector = [TBV.get_map_value_of_voxel(current_TBV_cond+1,coord)[0] for coord in rtRSA_obj.sel_func_coords]
                CS_vector = []
                while len(CS_vector) == 0:
                    CS_vector = TBV.get_all_map_values_of_roi(0,0)[0];  # get current pattern
                    
                all_rt_patterns.append(CS_vector)                      #store all patterns obtained in real-time

                #TBV.get_map_value_of_voxel(current_TBV_cond+1,[0,20,0])[0]
                #print('It took', time.time()-start, 'seconds.')
            
                ### select maximum similarity ### 
            
                R = np.zeros([nr_of_cond, 1])                           #create empty vector that will be filled with correlations between CS and target vectors
                for c in range(nr_of_cond):
                    R[c] = pearsonr(CS_vector, base_patterns[c].ravel())[0]                 #calculate correlation between CS and target vectors and store these in R
                all_rt_corr.append(R)                                   #store all correlations computed in real-time 

                print('Correlations: ', R)

                Max_sim = np.amax(R)                                    #search for largest correlation 
                Max_sim_index = np.argmax(R)                            #find index of largest correlation 
            
                Max_sim_indices.append(Max_sim_index)
                target_sim.append(Max_sim)
            
            

                angle_sets = np.zeros([nr_of_cond,nr_of_cond])          #create empty matrix in which each row will be filled with an angle set corresponding to a condition. 
                for i in range(nr_of_cond): 
                    a = 90-angles[i]                                    #calculate difference between 90° and the angle of condition
                    angle_sets[i] = [x+a for x in angles]     
                # will be used only if Rotation is 1. Fill matrix with the 4 'normalized' angle sets (One condition will have a max correlation and it's thermometer will be presented vertically - therefore, it is normalized to 90° 

            
                ### Allow rotation ###
            
                for x in range (nr_of_cond):
                    if Rotation == 0:                                   #If rotation is false (0), the angle set that is given in the beginning of this code is selected
                        angles = angles 
                        if Max_sim_index == x:                            
                            max_angle = angles[x]                       # place the thermometer at the emotion with maximum similarity
                            max_vector = base_patterns[x]
                    if Rotation == 1:                                   #If rotation is true (1), a specific angle set is selected so that the condition with the largest correlation points vertically 
                        if Max_sim_index == x:                          #Depending on what condition has a maximum correlation, a particular angle set is selected              
                            angles = angle_sets[x]                      #In this way, the thermometers will be plotted at the correct -normalized- angles
                            max_angle = angle_sets[x][x]                #The maximum angle will be the Xth value in the Xth row of the array
                            max_vector = base_patterns[x]
            
                ### create levels ###
            
                Space_between_circles = 100/nr_of_circles                                #calculate the space between the circles (= width of the wedge/levels)                    
                color_levels = 'gray'    #insert the color of the levels

                if Conditions[Max_sim_index] == task_condition: # change the color to orange if the emotion with the maximum similarity is the target one
                    color_levels = 'darkorange'  
                                                                  
                
                levels = []
                alpha = 0.6                                                              #insert alpha level to start with (the level will be increased by 0.1 over the levels)
                a = (100/nr_of_circles)                                                  #determines range of first level (will increase over levels)                                                         
            
                for x in range(nr_of_circles):                                           
                    Level = Wedge((0, 0), a, max_angle - 5 , max_angle + 5, color = color_levels, alpha = alpha, width = Space_between_circles) #create 5 levels of intensity, with variant opacity
                    levels.append(Level)
                    alpha = alpha + 0.1
                    a = a + Space_between_circles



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

                level_patch = [] #list of levels patch on the image to be removed at the next FB presentation 
            
                 
                if intensity <= 0.2:                               #if intensity value is between a certain range, that level will be added to the thermometer
                    level = 1
                    l = ax.add_patch(levels[0])
                    level_patch.append(l)
                elif intensity > 0.2 and intensity <= 0.4:
                    level = 2
                    for i in range(2):
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 0.4 and intensity <= 0.6:
                    level = 3
                    for i in range(3): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 0.6 and intensity <= 0.8:
                    level = 4
                    for i in range(4): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 0.8 and intensity <= 1:
                    level = 5
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 1 and intensity <= 1.2:
                    level = 6
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 1.2 and intensity <= 1.4:
                    level = 7
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)


                elif intensity > 1.4 and intensity <= 1.6:
                    level = 8
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)


                elif intensity > 1.6 and intensity <= 1.8:
                    level = 9
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

                elif intensity > 1.8:
                    level = 10
                    for i in range(5): 
                        l = ax.add_patch(levels[i])
                        level_patch.append(l)

            
                levels_thermometer.append(level)
            

                 ### plot red dot to indicate similarity ###
            
                if red_dot_presentation == 1:
                    if nr_of_cond == 2:                                               #if only two task_condition - only 1 neighbour
                        for x in range(nr_of_cond): 
                            if Max_sim_index == 0:                                   
                                sim_neighbour = R[1]
                                closeness = 1-(Max_sim/(Max_sim+sim_neighbour))       #calculate the closeness to the other condition
                                abs_angle_diff = abs(angles[1]-angles[0])             #calculate absolute angle difference between task_condition 
                                A = (angles[x]) + (closeness*abs_angle_diff)          #add calculated angle to the angle of the max thermometer
                            elif Max_sim_index == 1:         
                                sim_neighbour = R[0]
                                closeness = 1-(Max_sim/(Max_sim+sim_neighbour)) 
                                abs_angle_diff = abs(angles[1]-angles[0]) 
                                A = (angles[x]) - (closeness*abs_angle_diff)
            
                    elif nr_of_cond > 2:                                              #if more than 2 task_condition - 2 neighbours 
                        for x in range(nr_of_cond):               
                            if  x == Max_sim_index:
                                if x == 0:                                            #if the first value is the maximum similarity
                                    sim_neighbourL = R[x+1]                           #left neigbour is the second value (x+1) 
                                    angle_neighbourL = angles[x+1]     
                                    sim_neighbourR = R[-1]                            #right neighbour is the last value (-1)                 
                                    angle_neighbourR = angles[-1]
                                    abs_angle_diff_L = abs(angles[x] - angles[x+1])   #calculate difference between max thermometer angle and left neigbour
                                    abs_angle_diff_R = abs(360+angles[x]-angles[-1])  #calculate difference between max thermometer angle and right neigbour
                                elif x == (nr_of_cond - 1):                           #if the last value is the maximum similarity
                                    sim_neighbourL = R[0]                             #left neighbour is the first value 
                                    angle_neighbourL = angles[0]
                                    sim_neighbourR = R[x-1]                           #right neigbour is the second last value (x-1)
                                    angle_neighbourR = angles[x-1]
                                    abs_angle_diff_L = abs(360+angles[0]-angles[-1])
                                    abs_angle_diff_R = abs(angles[x] - angles[x-1])
                                else:                                                 #if a middle value is the maximum similarity 
                                    sim_neighbourL = R[x+1]                           #left neighbour is the next value (x+1)
                                    angle_neighbourL = angles[x+1]                    
                                    sim_neighbourR = R[x-1]                           #right neighbour is the previous value (x-1)
                                    angle_neighbourR = angles[x-1]
                                    abs_angle_diff_L = abs(angles[x]-angles[x+1])
                                    abs_angle_diff_R = abs(angles[x] - angles[x-1])
                    
                    # consider correlation distances instead of pearson to compute the closeness (to deal with negative correlation)
                    Max_diss = 1-Max_sim
                     
                    if sim_neighbourL >= sim_neighbourR:                              #check at what side of the max_condition the dot needs to be projected
                        closeness = (Max_diss/(Max_diss+ 1 - sim_neighbourL))              #calculate relative distance from the max_condition and the neighbour with highest similarity 
                        A = (angles[Max_sim_index]) + (closeness*abs_angle_diff_L)    #the red dot angle = max thermometer angle + angle_diff * relative distance 
                    elif sim_neighbourR >= sim_neighbourL:
                        closeness = (Max_diss/(Max_diss+ 1 - sim_neighbourR))
                        A = (angles[Max_sim_index]) - (closeness*abs_angle_diff_R)
        
                    x = 0
                    y = 0
                    end_x = 20 * math.cos(math.radians(A))                            #calculate X and Y coordinates of angle A 
                    end_y = y + 20 * math.sin(math.radians(A)) 
        
                    #plot red dot at specific angle on the inner circle 
                    dot = ax.plot( end_x, end_y, "o", color = 'red')
                

                ##################################
                ### Save the neurofeedback map ###
                ##################################
            
                semantic_map = os.path.join(Map_folder, "map_subj_{}_Taskblock{}_timepoint{}.png".format(sub_id, (b + 1)/2, timepoint))
            
                fig.savefig(semantic_map) #save semantic map as figure to load in expyriment and show it to the participant

        

                # probably better to show it directly here in case the next TBV timepoint gets lost
                # Otherwise consider showing it at the next time point

                stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
                stim.present() 
                #trial_presentation = exp.clock.stopwatch_time/1000                                 #save at what time the trial starts

                toc = time.perf_counter()                                                     #end of time needed to generate semantic map 
                print(f"This semantic map has been created in {toc - tic:0.4f} seconds")

                task_block_number.append(b)
                timepoints.append(tbv_timepoint)  #make list of all timepoints (used in output file) in volumes for the feedback presentation


                # remove dot and thermometer level to clean the axis for the next feedback presentation
                dot.pop(0).remove()
                for l in level_patch:
                    l.remove()


            trial_presentation = exp.clock.stopwatch_time/1000                                 #save at what time the trial starts                                                           
            Block_names.append(Block_name)

            if tbv_timepoint != timepoint: #some time points where missing

                for missing_t in range(timepoint,tbv_timepoint):
                    print(f'Missed Time Point: {missing_t}, Condition: {Block_names[-1]}') 
                    logging.info(f'{TBV_start_time:.2f}     {missing_t}     {(trial_presentation - TBV_start_time):.2f}   {Block_names[-1]}') 
                    if missing_t in baselines_onset:
                        #load the baseline figure
                        semantic_map = os.path.join(Map_folder, "map_subj_{}_baseline.png".format(sub_id)) #plot baseline figure
                        stim = expyriment.stimuli.Picture(semantic_map)                                                                        
                        stim.present() 
                        logging.info(f'TimePoint {missing_t}: Presenting Baseline with delay')
                    if missing_t in task_onset:
                        # show semantic map highlighting the target emotion
                        semantic_map = os.path.join(Map_folder, "map_subj_{}_task.png".format(sub_id))
                        stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
                        stim.present() 
                        logging.info('TimePoint {missing_t}: Presenting Task Cue with delay')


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

        print('Done.')
        
    
    except Exception as e:
        print(str(e))


    print('\nPress Enter to exit...') 
    input()
    #except e:
    #    disp(str(e))



if __name__ == '__main__':

    if len(sys.argv)>2:
        try:
            run_NF(sys.argv[1], sys.argv[2]) #from the gui
        except Exception as e:
            print(str(e))


        print('\nPress Enter to exit...') 
        
    else:
        run_NF() #from the terminal
