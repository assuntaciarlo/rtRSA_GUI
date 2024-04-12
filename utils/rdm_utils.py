# -*- coding: utf-8 -*-
"""
Created on Thu Nov 10 16:38:14 2022

@author: aciarlo@unisa.it
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib


def upper_tri(RDM):
    
    '''
    upper_tri returns the upper triangular index of an RDM

    Parameters:
    --------------------------------------------------------------------------
    RDM : 2D numpy array
        squareform RDM

    Outputs:
    --------------------------------------------------------------------------
    1D array : 1D numpy array
        upper triangular vector of the RDM
         
    '''
    
    # returns the upper triangle
    m = RDM.shape[0]
    r, c = np.triu_indices(m, 0)
    return RDM[r, c]

def compute_RDM(data, searchlight):
    
    '''
    
    '''
    #create new volume for the searchlight to use as mask
    X = data[:,searchlight]
    rdm = 1 - np.corrcoef(X)
    
    return upper_tri(rdm)



def annotate_heatmap(im, data=None, valfmt="{x:.2f}",
                     textcolors=("black", "white"),
                     threshold=None, **textkw):
    """
    A function to annotate a heatmap.

    Parameters
    ----------
    im
        The AxesImage to be labeled.
    data
        Data used to annotate.  If None, the image's data is used.  Optional.
    valfmt
        The format of the annotations inside the heatmap.  This should either
        use the string format method, e.g. "$ {x:.2f}", or be a
        `matplotlib.ticker.Formatter`.  Optional.
    textcolors
        A pair of colors.  The first is used for values below a threshold,
        the second for those above.  Optional.
    threshold
        Value in data units according to which the colors from textcolors are
        applied.  If None (the default) uses the middle of the colormap as
        separation.  Optional.
    **kwargs
        All other arguments are forwarded to each call to `text` used to create
        the text labels.

    Returns
    ----------
    texts 
    
    """

    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    # Normalize the threshold to the images color range.
    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max())/2.

    # Set default alignment to center, but allow it to be
    # overwritten by textkw.
    kw = dict(horizontalalignment="center",
              verticalalignment="center")
    kw.update(textkw)

    # Get the formatter in case a string is supplied
    if isinstance(valfmt, str):
        valfmt = matplotlib.ticker.StrMethodFormatter(valfmt)

    # Loop over the data and create a `Text` for each "pixel".
    # Change the text's color depending on the data.
    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j, i, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts



def plot_rdm(rdm,cond,title,outfile=None):
    
    fig, ax = plt.subplots()
    im = ax.imshow(rdm, cmap = 'coolwarm', vmin = -1, vmax = 1)
    # Show all ticks and label them 
    ax.set_xticks(np.arange(len(cond)))
    ax.set_yticks(np.arange(len(cond)))
    ax.set_xticklabels(cond)
    ax.set_yticklabels(cond)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
             rotation_mode="anchor")
    annotate_heatmap(im,rdm, "{x:.2f}",textcolors=('k','k'))

    if outfile is not None:
        plt.savefig(outfile,bbox_inches='tight')

    plt.show()
