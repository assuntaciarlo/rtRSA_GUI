# -*- coding: utf-8 -*-
"""
Created on Mon Dec 12 12:08:58 2023

@author: aciarlo@unisa.it
"""

# !/usr/bin/env python
# coding: utf-8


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

from expyriment import control, design, io, misc, stimuli
from expyriment.misc import constants
from expyriment_stash.extras.expyriment_io_extras import tbvnetworkinterface

#SCAN_TRIGGER = 's'
#SCAN_TRIGGER_LTP_ADDRESS = None  # None = USB (keyboard emulation)

def run_localiser(current_condition):

    try:
        Images_folder = os.path.dirname(os.path.realpath(__file__)) + "\\images\\images_localiser"
        task_image = Images_folder + "\\" + current_condition + ".png"
        baseline_image = Images_folder + "\\Baseline.png"

        try:
            if not(os.path.exists(task_image)):
                raise FileNotFoundError(f'File {task_image} not found')

            if not(os.path.exists(baseline_image)):
                raise FileNotFoundError(f'File {baseline_image} not found')

        except Exception as e:
            exit(str(e))

        ###############################
        ###    GENERAL SETTINGS     ###
        ###############################

        # SETTINGS
        BLOCK_LENGTH = 20  # In volumes
        NR_REPETITIONS = 10  # For each block (rest and imagery)
        TR = 1.0
        SCAN_TRIGGER = misc.constants.K_s
        SCAN_TRIGGER_LTP_ADDRESS = None  # None = USB (keyboard emulation)
        io.Keyboard.set_quit_key('esc')
        events = []

        ###############################
        ### START OF THE EXPERIMENT ###
        ###############################

        # DESIGN
        design.defaults.experiment_background_colour = [216,220,214]
        exp = design.Experiment("RSA Emotions Localiser")
        control.set_develop_mode(on=False)  # comment when running real experiment
        control.defaults.window_mode = True
        control.defaults.window_size = [1920, 1080]
        control.defaults.colour = [216,220,214] #[0, 0, 0]
        control.defaults.no_frame = True
        control.initialize(exp)

        ### show instruction and fixation ###

        blocks = {"baseline": stimuli.Picture(baseline_image),
                  "imagery": stimuli.Picture(task_image)}

        for condition in blocks:
            blocks[condition].preload()

        for repetition in range(NR_REPETITIONS):
            for condition in ("baseline", "imagery"):
                b = design.Block()
                b.set_factor("Condition", condition)
                t = design.Trial()
                t.add_stimulus(blocks[condition])
                b.add_trial(t)
                exp.add_block(b)
        exp.add_block(exp.blocks[0].copy()) #last baseline

        # IO
        trigger = exp.keyboard  # For USB (keyboad emulation) trigger

        # RUN
        control.start()
        instruction_screen = os.path.join(Images_folder, "instructions_localiser.png")
        instruction = stimuli.Picture(instruction_screen)  # show instruction
        instruction.present()
        trigger.wait(SCAN_TRIGGER)  # Initial scanner sync
        exp.clock.reset_stopwatch()
        for block in exp.blocks:
            start = exp.clock.stopwatch_time
            block.trials[0].stimuli[0].present()
            exp.clock.wait(BLOCK_LENGTH * 1000,
                           process_control_events=True)
            #find a way to compute condition name
            events.append([block.factor_names,start/1000,exp.clock.stopwatch_time/1000])


        control.end()
        print(events)


    except Exception as e:
        print(str(e))

    print('\nPress Enter to exit...')
    input()


if __name__ == '__main__':

    if len(sys.argv) > 1:
        run_localiser(sys.argv[1])  # from the gui
    elif len(sys.argv) == 1:
        run_localiser(sys.argv[1])  #from terminal
    else:
        print('Input condition name is missing!')
