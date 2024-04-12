'''
Create figures for localiser
'''

import matplotlib.pyplot as plt
import numpy as np
import math, os
import matplotlib
from pathlib import Path
from PIL import Image, ImageOps
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Circle, Wedge, Polygon


#########################
### insert parameters ###
#########################

angles = [45, 135, 225, 315]  # insert at what angle the conditions must be plotted
nr_of_circles = 5  # Define nr of circles (= nr of levels)

### Paths of folders ###
#Images_folder = 'C:/Users/assun/Documents/Projects/RSA_NF_Aachen/rtRSA_GUI_NFsetupAachen/rtRSA_GUI/images' # Folder with thermometer labels + instructions
Images_folder = 'E:/DataAachen/RSA_NF_Aachen/rtRSA_GUI_NFsetupAachen/rtRSA_GUI/images'
Output_folder = f'{Images_folder}/images_localiser'

### Conditions ###
Conditions = [ 'Anger','Enthusiasm', 'Joyfulrelaxation', 'Sadness',  'Baseline']

### create semantic map ###

for Current_condition in Conditions:

    fig, ax = plt.subplots(1, figsize=(20, 20))  # create figure
    fig.patch.set_facecolor('xkcd:light gray')
    ax.set_aspect(1)
    plt.axis('off')  # remove axis

    for i in range(nr_of_circles):
        radius = (100 / nr_of_circles) * (
                i + 1)  # ensure to have equal distance between circles - independent of nr of circles
        circle = plt.Circle((0, 0), radius, fill=False)  # create circle
        ax.add_patch(circle)  # add circle to figure

    plt.xlim(-200, 200)  # define borders of grid
    plt.ylim(-200, 200)

    ### plot thermometer border ###

    for i in range(len(angles)):
        angle = angles[i]
        endy = 115 * math.sin(math.radians(angle))  # find endpoint 1 (y coordinate) to plot mental state image
        endx = 115 * math.cos(math.radians(angle))  # find enpoint 2 (x coordinate) to plot mental state image

        Line_1_y = 100 * math.sin(math.radians(angle + 5))  # find endpoints of line 1: angle + 5 degrees
        Line_1_x = 100 * math.cos(math.radians(angle + 5))
        Line_2_y = 100 * math.sin(math.radians(angle - 5))  # find endpoints of line 2: angle - 5 degrees
        Line_2_x = 100 * math.cos(math.radians(angle - 5))

        ax.plot([0, Line_1_x], [0, Line_1_y],
                color='black')  # plot the two lines - from origin of the circle to the endpoints.
        ax.plot([0, Line_2_x], [0, Line_2_y], color='black')

        ### add images to the thermometers ###



        if Current_condition  == Conditions[i]:  # turn image of current condition orange
            path1 = os.path.join(Images_folder, "icons/{}.png".format(
                '_' + Conditions[i] + 'C_'))  # define path of thermometer labels
            therm_color = 'darkorange'
            alpha = 0.6
        else:
            path1 = os.path.join(Images_folder, "icons/{}.png".format(
            '_' + Conditions[i] + '_'))  # define path of thermometer labels
            therm_color = 'gray'
            alpha = 0.15

        image = plt.imread(path1)  # read image that is used as marker
        #print(ax.figure.dpi)
        im = OffsetImage(image, zoom=12 / 100)
        im.image.axes = ax
        ab = AnnotationBbox(im, (endx, endy), frameon=False,
                            pad=0.0, )  # plot image at the correct coordinates (endx, endy)
        ax.add_artist(ab)

        Thermometer_background = Wedge((0, 0), 100, angle - 5, angle + 5, color=therm_color,
                                       alpha=alpha)  # create wedge to make 'thermometer' gray-ish
        ax.add_patch(Thermometer_background)


    fig.savefig(f'{Output_folder}/{Current_condition}.png', dpi=132)


