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
- First, the parameters of the experiment are defined (e.g. number of conditions, number of timepoints, number of voxels etc)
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
- feedback_folder
- project_name
- target_folder

The script requires the following inputs from the GUI:
- nr_of_circles
- angles
- conditions
- Rotation
- red_dot_presentation

The script requires the following inputs from the rtRSA script:
- func_coords
- sel_base_patterns
- sel_func_coords
- conditions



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

import expyriment
from expyriment import control, design, io, misc, stimuli
from expyriment.misc import constants
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface

SCAN_TRIGGER = misc.constants.K_s


def run_NF(sub_id=None, sub_dir=None):

    try:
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
        conditions = [TBV.get_project_name()[0].split('_')[0]]   #insert condition names 
        angles = [45, 135, 225, 315]                                              #insert at what angle the conditions must be plotted 
        nr_of_circles = 5                                                        #Define nr of circles (= nr of levels)
        
        ### Extra functions ### 
        Rotation = 0                                                             #rotation function (1 = ON; 0 = OFF): if ON, the plot rotates so that the max thermometer is at 90°
        red_dot_presentation = 1                                                 #red dot function (1 = ON; 0 = OFF): if ON, a red dot is plotted on inner circle to indicate relative similarity to neighbouring categories 
        
        ### Paths of folders ###
        Images_folder = os.path.dirname(os.path.realpath(__file__)) + "\\images"                  #Folder with thermometer labels + instructions
        
        #folder where the feedbak images will be stored
        #Map_folder =  TBV.get_feedback_folder()[0] + '/NF_images'
        Map_folder =  tbv_target_folder + '/NF_images'
        os.makedirs(Map_folder, exist_ok=True)
        
        ### order of conditions ###
        
        block_names = ['Baseline']

        ### condition timings ###

        # define onset and offsets for each condition
        task_duration, baseline_duration = 20, 20

        end_stimuli = 420 #20*11baseline + 20*10task
        baselines_onset = np.arange(1,end_stimuli,40)
        baselines_offset = baselines_onset + 19

        task_onset = np.arange(21,end_stimuli-20,40)
        task_offset = task_onset + 19 
                
        
        ################################
        ###   Read localiser data    ###
        ################################
        
        
        
        nr_of_cond = len(rtRSA_obj.conditions)
           
        nr_of_voxels = rtRSA_obj.func_coords.size
        
        Conditions = rtRSA_obj.conditions
        
        if len(Conditions) != len(angles):
            raise Exception('ERROR: the number of angles must equal the number of conditions')


        ####################################
        ### Create first baseline figure ###
        ####################################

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

        plt.savefig(os.path.join(Map_folder, "map_subj_{}_timepoint_{}.png".format(sub_id, 0)))   #save semantic map as figure to load in expyriment and show it to the participant
        
        fig.clear()
        plt.close('all')

            
        ###############################
        ### START OF THE EXPERIMENT ###
        ###############################
        design.defaults.experiment_background_colour = [216,220,214]

        exp = design.Experiment("RSA emotions")                    #Create a new experiment in expyriment
        control.set_develop_mode(on=False)                                    #comment when running real experiment
        
        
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
                         
        #wait for the first scanner trigger
        trigger = exp.keyboard
        trigger.wait(SCAN_TRIGGER)  # Initial scanner sync
        exp.clock.reset_stopwatch() # reset the general clock after the first trigger


        #present baseline first
        semantic_map = os.path.join(Map_folder, "map_subj_{}_timepoint_{}.png".format(sub_id, 0))
        stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
        stim.present() 
        
        ### start of feedback trials ###
        
        timepoints = []
        Max_sim_indices = []
        levels_thermometer = []
        raw_intensities = []
        #Block_names = ['Baseline']
        Block_names = []
        ### useful output
        all_rt_corr = []
        all_rt_patterns = []

        
        while TBV.get_expected_nr_of_time_points()[0] < 20:
            time.sleep(0.5)


        expected_timepoints = TBV.get_expected_nr_of_time_points()[0]

        print(f'TBV expected number of time points: {expected_timepoints}')

        nr_of_timepoints = expected_timepoints
        
        b = 0                                           #go over each block 
        Block = expyriment.design.Block(name="Block_{}".format(b+1))                #create block in expyriment and add it
        Block.set_factor('condition',  block_names[b])                
        exp.add_block(Block)
        p = 0
        Time = exp.clock.stopwatch_time                                                    # register start of the experiment in TBV releative to the scanner start
        number_of_blocks = 1


        current_TBV_cond = -1


        for timepoint in range(1,expected_timepoints + 1):                                       #go over each time point within one block
        
            while TBV.get_current_time_point()[0] < timepoint:
                print(TBV.get_current_time_point()[0])
                time.sleep(0.01)
        
            timepoints.append(timepoint)  #make list of all timepoints (used in output file) in volumes
                                      
        
            #current_TBV_cond = TBV.get_current_protocol_condition()[0] -1
            

            if timepoint in baselines_onset:
                current_TBV_cond = -1
                Block_name = 'Baseline'
                
            elif timepoint in task_onset:
                current_TBV_cond = 0
                Block_name = conditions[current_TBV_cond]
                

            if block_names[-1] != Block_name:
                block_names.append(Block_name)
                b += 1                                       #go over each block 
                Block = expyriment.design.Block(name="Block_{}".format(b+1))                #create block in expyriment and add it
                Block.set_factor('condition',  block_names[b])                
                exp.add_block(Block)
                p = 0
                number_of_blocks += 1
            p += 1
        


            tic = time.perf_counter()                                               #added to time how long it takes to generate and present one semantic map
        
                                                                   
            #while TBV.get_current_time_point()[0] < timepoint+1:
            #    time.sleep(0.5)
        
        
            #print(Block_name+' '+str(p))
            #print(p)
            Block_names.append(Block_name)
            print(f'TBV Current Time Point: {timepoint}, Condition: {Block_names[-1]}') 

        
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
            
                path3 = os.path.join(Images_folder, "icons/{}.png".format('_'+Block_name+'_'))     #define path of thermometer of current condition 
        
        
        
                if Block_name == 'Baseline' and (p >= 18) and Block_name == Conditions[i]:                   #turn image of next condition orange for last two baseline timepoints (p = 7, p = 8) 
                    path1 = os.path.join(Images_folder, "icons/{}.png".format('_'+Conditions[i]+'C_'))  #define path of thermometer labels
                elif Block_name != 'Baseline' and Block_name == Conditions[i]:                                                      #turn thermometer label of current condition green. For reasoning, see above  
                    path1 = os.path.join(Images_folder, "icons/{}.png".format('_'+Conditions[i]+'C_'))  #define path of thermometer labels
            
                image = plt.imread(path1)                                                   #read image that is used as marker
                im = OffsetImage(image, zoom=12/100)
                im.image.axes = ax
                ab = AnnotationBbox(im, (endx,endy), frameon=False, pad=0.0,)               #plot image at the correct coordinates (endx, endy)
                ax.add_artist(ab)
        
        
                Thermometer_background = Wedge((0, 0), 100, angle-5 , angle + 5, color = 'gray', alpha = 0.15) #create wedge to make 'thermometer' gray-ish
                ax.add_patch(Thermometer_background)

            ### create localizer matrix ###
        
            P = rtRSA_obj.sel_base_patterns
            
        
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
        
            Space_between_circles = 100/nr_of_circles                                #calculate the space between the circles (= width of the wedge/levels)                    
            color_levels = 'gray'                                                   #insert the color of the levels 
            max_angle = angles[Max_sim_index]
            
            levels = []
            alpha = 0.6                                                              #insert alpha level to start with (the level will be increased by 0.1 over the levels)
            a = (100/nr_of_circles)                                                  #determines range of first level (will increase over levels)                                                         
        
            for x in range(nr_of_circles):                                           #makes sure that intensity is projected on target thermometer for first 3 timepoints 
                if p <= 4: 
                    for i in range(len(angles)):
                        if Block_name == Conditions[i]:
                            max_angle = angles[i]
                for i in range(len(angles)):
                    if Block_name == Conditions[i] and Max_sim_index == i:
                        color_levels = 'darkorange'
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
        
            if intensity >= 0.2 and intensity < 0.4:                               #if intensity value is between a certain range, that level will be added to the thermometer
                level = 1
                if Block_name != 'Baseline':                                       #level are only added in condition blocks, not during baseline
                    ax.add_patch(levels[0])
            elif intensity >= 0.4 and intensity < 0.6:
                level = 2
                for i in range(2):
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 0.6 and intensity < 0.8:
                level = 3
                for i in range(3): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 0.8 and intensity < 1:
                level = 4
                for i in range(4): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 1 and intensity < 1.2:
                level = 5
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 1.2 and intensity < 1.4:
                level = 6
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 1.4 and intensity < 1.6:
                level = 7
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 1.6 and intensity < 1.8:
                level = 8
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 1.8 and intensity < 2:
                level = 9
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
            elif intensity >= 2:
                level = 10
                for i in range(5): 
                    if Block_name != 'Baseline':
                        ax.add_patch(levels[i])
        
            levels_thermometer.append(level)
        
        
            ### plot red dot to indicate similarity ###
        
            if red_dot_presentation == 1:
                if nr_of_cond == 2:                                               #if only two conditions - only 1 neighbour
                    for x in range(nr_of_cond): 
                        if Max_sim_index == 0:                                   
                            sim_neighbour = R[1]
                            closeness = 1-(Max_sim/(Max_sim+sim_neighbour))       #calculate the closeness to the other condition
                            abs_angle_diff = abs(angles[1]-angles[0])             #calculate absolute angle difference between conditions 
                            A = (angles[x]) + (closeness*abs_angle_diff)          #add calculated angle to the angle of the max thermometer
                        elif Max_sim_index == 1:         
                            sim_neighbour = R[0]
                            closeness = 1-(Max_sim/(Max_sim+sim_neighbour)) 
                            abs_angle_diff = abs(angles[1]-angles[0]) 
                            A = (angles[x]) - (closeness*abs_angle_diff)
        
                elif nr_of_cond > 2:                                              #if more than 2 conditions - 2 neighbours 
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
        
                if sim_neighbourL > 0 or sim_neighbourR > 0: 
                    if sim_neighbourL >= sim_neighbourR:                              #check at what side of the max_condition the dot needs to be projected
                        closeness = 1-(Max_sim/(Max_sim+sim_neighbourL))              #calculate relative distance from the max_condition and the neighbour with highest similarity 
                        A = (angles[Max_sim_index]) + (closeness*abs_angle_diff_L)    #the red dot angle = max thermometer angle + angle_diff * relative distance 
                    elif sim_neighbourR >= sim_neighbourL:
                        closeness = 1-(Max_sim/(Max_sim+sim_neighbourR))
                        A = (angles[Max_sim_index]) - (closeness*abs_angle_diff_R)
        
                    x = 0
                    y = 0
                    end_x = 20 * math.cos(math.radians(A))                            #calculate X and Y coordinates of angle A 
                    end_y = y + 20 * math.sin(math.radians(A)) 
        
                    if Block_name != 'Baseline' and p > 4:
                        #ax.plot([x, end_x], [y,end_y], "o", color = 'red')                #plot red dot at specific angle on the inner circle 
                        ax.plot( end_x, end_y, "o", color = 'red')
            
            ##################################
            ### Save the neurofeedback map ###
            ##################################
        
            
        
            plt.savefig(os.path.join(Map_folder, "map_subj_{}_timepoint_{}.png".format(sub_id, timepoint)))   #save semantic map as figure to load in expyriment and show it to the participant
            fig.clear()
            plt.close('all')
            
            semantic_map = os.path.join(Map_folder, "map_subj_{}_timepoint_{}.png".format(sub_id, timepoint))
        
            ### run trials in expyriment ###
        
            trial = expyriment.design.Trial()                                             #Design a trial            
            stim = expyriment.stimuli.Picture(semantic_map)                               #creat stimulus (= semantic map)                                           
            stim.present()                                                                #present stimulus
            trial_presentation = exp.clock.stopwatch_time                                 #save at what time the trial starts
    
            toc = time.perf_counter()                                                     #end of time needed to generate semantic map 
            #print(f"This semantic map has been created in {toc - tic:0.4f} seconds")
        
            trial.add_stimulus(stim)                                                      #Add stimulus to trial, add trial to block 
            Block.add_trial(trial) 
            
            exp.data_variable_names = ["TBV start","Timepoint", "Timing trial", "Condition"]  #create ouput data file
            exp.data.add([Time, timepoint, trial_presentation, Block_names[-1]]) 
        
            #OUTPUT FILE expyriment: 
            # Time = time start of TBV (relative to first scanner trigger)
            # timepoint = volume index (starting from 1) 
            # Timing trial = shows at what time the trial has been presented (relative to first scanner trigger)
            # condition = gives name of condition (e.g. baseline, emotion)
        
        control.end()
        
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
        for i in range((nr_of_timepoints)):    #check whether correct thermometer is filled. 1 = correct, 0 = incorrect 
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
        run_NF(sys.argv[1], sys.argv[2]) #from the gui
    else:
        run_NF() #from the terminal
