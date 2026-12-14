# COPY FUNCTIONS DIRECTLY FROM read_batch_v8, but only required for post-training

import matplotlib.pyplot as plt
import numpy as np

def plot_waveform_horizontal(plt, waveform, sensor_distance, last_shape_dim=0, upto=-1, scale_val=1, log_fft=False, xlabel=True, ylabel=True, skip_index=None, color='k'):
    #waveform dimension [25, 400]
    for i,dis in enumerate(sensor_distance):
        #print(waveform)
        if skip_index is not None:
            if i in skip_index:
                continue
        plt.plot(dis+waveform[i,:upto,last_shape_dim]*scale_val,range(len(waveform[i,:upto,last_shape_dim])), color=color, linewidth=0.85)#.shape[1]))
    plt.invert_yaxis()
    if xlabel:
        plt.set_xlabel('Distance (m)')
    else:
        plt.set_xticklabels([])
        
    if ylabel:
        plt.set_ylabel('Time (ms)')
    else:
        plt.set_yticklabels([])
        
    if log_fft:
        plt.set_xscale("log", base=10)
    return np.min(waveform[...,last_shape_dim]), np.max(waveform[...,last_shape_dim])

