#Requirment: In a folder, with a subfolder - Saved_Models, Profiles, modules(optional)

#v2_added skip_source_waveform_list, v4 used now, added_summary print of each files
# Includes residual plots
# Added safe_mode for loading in Computer (some chance only not guarenteed, however make sure it is false for frontera (TF 2.1.1)
#Sept 26_ Added csv creator

#v3 Nov18: Added load_models_each_Dataset 
#v5 Mar8: Readjusted for classes (new methods)
#v5: filter_n_profile = None, store_n_profiles_test=False

#TO DO take MAE, and all calculation from model run, and merge this into error_load.py file

import tensorflow as tf
import pandas as pd
import numpy as np
import os, shutil, pickle
import time
import modules.modules_prediction.lisousi_processing_v1 as lisousi
import modules.modules_prediction.pred_Read_batch_v8 as read_batch
import modules.run_models_get_settings as get_settings
import modules.modules_prediction.pred_plots_v5 as plots
import modules.modules_prediction.pred_tf_model_run_new_v13 as model_run
import importlib
import matplotlib.pyplot as plt

def mean_absolute_percentage_error(y, y_pred):
    mape = tf.reduce_mean(tf.abs(tf.divide(tf.subtract(y, y_pred), y))) * 100.0
    return mape
        
def zero_padding_and_trim_each(waveform_np, freq=1000, pad_time=0, upto_time=None):
    #upto_time is in ms
    batch_size = np.shape(waveform_np)[0]
    org_waveform_len = np.shape(waveform_np)[2]
    #print(org_waveform_len)
    if upto_time is not None:
        org_waveform_len = int(upto_time * 1000/freq)
    #    print(upto_time * 1000/freq)
        
    if isinstance(pad_time, list):
        if len(pad_time)!=batch_size:
            raise Exception(f"ERROR: len of pad_time {len(pad_time)} is not equal to batch_size{batch_size}")
        paddings = [int(i*freq) for i in pad_time]
    else: 
        if  pad_time<0:
            raise exception("pad time should be greater or equal to 0")
        paddings = [int(pad_time*freq) for _ in range(batch_size)]
    
    
    print(f"Pad_time = {[i/1000 for i in paddings]}")
    zero_prefixed_waveforms = []
 
    for i in range(batch_size):
        random_padding = paddings[i]
        padded_waveform = np.pad(waveform_np[i], ((0, 0), (random_padding, 0)), mode='constant')  #Removed last , (0, 0)
        zero_prefixed_waveforms.append(padded_waveform[:, :org_waveform_len])
    zero_prefixed_waveforms = np.stack(zero_prefixed_waveforms)
    
    return zero_prefixed_waveforms

def search_path(root_folder, filename, n_dir_search=0):
    """
    Search for a filename in the root_folder, looking in subdirectories up to n_dir_search levels deep.

    Parameters:
    root_folder (str): The root directory to start the search.
    filename (str): The name of the file to search for.
    n_dir_search (int): The maximum depth of directories to search within. 0 means only search in root_folder.

    Returns:
    str: The full path to the file if found, or None if not found.
    """
    for dirpath, dirnames, filenames in os.walk(root_folder):
        # Calculate the current depth by counting the separators in dirpath relative to root_folder
        depth = dirpath[len(root_folder):].count(os.sep)

        # If current depth exceeds n_dir_search, skip the rest of this directory
        if depth > n_dir_search:
            dirnames[:] = []  # Don't walk into subdirectories
            continue

        # Check if the filename is in the current directory's files
        if filename in filenames:
            return os.path.join(dirpath, filename)
    
    return None  # Return None if the file was not found

def load_Arc_model_w_verification(model_id, model_params):
    model_class, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms, norm_x_excl_receivers = get_settings.get_model_settings(model_id)

    if model_params is not None:
        assert fft_option == model_params['fft_option'], f"{fft_option} != {model_params['fft_option']}"
        assert filter_wn == model_params['filter_wn'], f"{filter_wn} != {model_params['filter_wn']}"
        assert fft_size_eq_time == model_params['fft_size_eq_time'], f"{fft_size_eq_time} != {model_params['fft_size_eq_time']}"
        assert time_upto == model_params['time_upto'], f"{time_upto} != {model_params['time_upto']}"
        assert dc_correction == model_params['dc_correction'], f"{dc_correction} != {model_params['dc_correction']}"
        assert cosine_taper_ms == model_params['cosine_taper_ms'], f"{cosine_taper_ms} != {model_params['cosine_taper_ms']}"
        assert norm_x_excl_receivers == model_params['norm_x_excl_receivers'], f"{norm_x_excl_receivers} != {model_params['norm_x_excl_receivers']}"
        
    return model_class

def verify_Arc_model(acc_16_df, acc_16, min_precision=0.0001):
    if len(acc_16_df)==0:
        raise Exception("Model have no accuracies_16 set for verification. Model not ready to load for predictions")
    else:
        # changed from decimal point to precision checks.
        diff = np.array([np.abs(i-j) for i,j in zip(acc_16, acc_16_df)])
        prec_val = np.array([1 if i<=min_precision else 0 for i in diff])
        n_wrong = 16 - np.sum(prec_val)
                
        if np.prod(prec_val)==0:
            raise Exception(f"Model parameters not verified! Accuracy_16s precise only upto {np.max(diff)}(> required precision: {min_precision}). #{n_wrong}/16 failed tests. On (csv, from loading, precision, pass(1)/fail(0)) sets: {[(i,j,k,l) for i,j,k,l in zip(acc_16_df,acc_16,diff,prec_val)]}")
        else:
            print(f"PASSED VERIFICATION: 16/16 success tests up to required min. precision {min_precision}. Actual min. precision = {np.max(diff)}.")

def pre_processing_for_prediction(Arc_model, zero_pad, prediction_waveforms, prediction_profiles, time_upto, norm_x , norm_x_fft, norm_vs, fft_option, read_file_dtype, dc_correction, cosine_taper_ms, order_filter, order_norm, order_fft, filter_wn, norm_x_excl_receivers, fft_size_eq_time, norm_each_time_domain, detailed_print=True):
    if detailed_print:
        summarize_head="pred_Data"
    else:
        summarize_head='no_summary'
    pred_y = prediction_profiles
    pred_data = zero_padding_and_trim_each(prediction_waveforms, freq=1000, pad_time=zero_pad, upto_time=time_upto)        
    pred_data, pred_y, string = read_batch.process_waveforms_images(pred_data, pred_y,
                                                                    norm_x , norm_x_fft, norm_vs, fft_option, read_file_dtype,
                                                                    dc_correction=dc_correction, cosine_taper_ms=cosine_taper_ms, 
                                                                    order_filter=order_filter, order_norm=order_norm, order_fft=order_fft,
                                                                    summarize_head=summarize_head, 
                                                                    filter_wn=filter_wn, norm_x_excl_receivers = norm_x_excl_receivers, 
                                                                    fft_size_eq_time=fft_size_eq_time, norm_each_time_domain=norm_each_time_domain)
    return pred_data, pred_y, string


def get_default_predictions(Arc_model, to_def16_pkl_file, zero_pad, time_upto, norm_x , norm_x_fft, norm_vs, fft_option, read_file_dtype, 
                            dc_correction, cosine_taper_ms, order_filter, order_norm, order_fft, filter_wn, norm_x_excl_receivers, fft_size_eq_time, norm_each_time_domain, detailed_print=True):
        
    with open(to_def16_pkl_file,"rb") as f:
        default_to_predicts = pickle.load(f)
    #print("KEYS AND THEIR INDICES")
    #print([[i, key] for i,key in enumerate(default_to_predicts.keys())])
    
    to_run_idx = [i for i in range(16)]
    all_keys = [key for key in default_to_predicts.keys()]
    selected_keys = [all_keys[i] for i in to_run_idx]
    prediction_headings = [key for key in selected_keys]
    prediction_waveforms = np.concatenate([default_to_predicts[key][0][None] for key in selected_keys])
    prediction_profiles = np.concatenate([default_to_predicts[key][1][None] for key in selected_keys])

    if detailed_print:
        print(len(prediction_headings), prediction_waveforms.shape, prediction_profiles.shape)

    pred_data, pred_y, string = pre_processing_for_prediction(Arc_model, zero_pad, prediction_waveforms, prediction_profiles, time_upto, 
                                                              norm_x, norm_x_fft, norm_vs, fft_option, read_file_dtype, 
                                                              dc_correction=dc_correction, cosine_taper_ms=cosine_taper_ms,
                                                              order_filter=order_filter, order_norm=order_norm, order_fft=order_fft,
                                                              filter_wn=filter_wn, norm_x_excl_receivers = norm_x_excl_receivers, fft_size_eq_time=fft_size_eq_time, 
                                                              norm_each_time_domain=norm_each_time_domain, detailed_print=detailed_print)

    test_y_hat_op = Arc_model.predict(pred_data)
    acc16=[]
    for i in to_run_idx:
        acc16.append(float(model_run.mean_absolute_percentage_error(pred_y[i], test_y_hat_op[i]).numpy())) 

    if detailed_print:
        c_limits=[0,2000]
        cmap_style='gist_earth_r'
        fig, axs = plt.subplots(4,2)
        for idx in range(4):
            ax = axs[idx,0]
            ax.imshow(pred_y[idx], cmap=plt.get_cmap(cmap_style), vmin=c_limits[0], vmax=c_limits[1], extent=[5,55,20,0])
            ax.set_xticks([5,30,55])
    
            ax = axs[idx,1]
            ax.imshow(test_y_hat_op[idx], cmap=plt.get_cmap(cmap_style), vmin=c_limits[0], vmax=c_limits[1], extent=[5,55,20,0])
            ax.set_xticks([5,30,55])
        plt.show()
    return acc16

def check_acc_16(acc_16, acc_16_df, max_n=8):
    n_wrong=0
    n=-1
    while n_wrong == 0 and n<=max_n:
        n+=1
        for a1, a2 in zip(acc_16, acc_16_df):
            #print(a1,a2,n_wrong)
            if np.round(a1, n)!= np.round(a2, n):
                n_wrong+=1
        
    return n, n_wrong


def get_predictions(Arc_model, prediction_waveforms, prediction_profiles, zero_pad, time_upto, norm_x , norm_x_fft, norm_vs, fft_option, read_file_dtype, 
                            dc_correction, cosine_taper_ms, order_filter, order_norm, order_fft, filter_wn, norm_x_excl_receivers, fft_size_eq_time, norm_each_time_domain):
    #prediction_profiles = None
    pred_data, pred_y, string = pre_processing_for_prediction(Arc_model, zero_pad, prediction_waveforms, prediction_profiles, time_upto, 
                                                              norm_x, norm_x_fft, norm_vs, fft_option, read_file_dtype, 
                                                              dc_correction=dc_correction, cosine_taper_ms=cosine_taper_ms,
                                                              order_filter=order_filter, order_norm=order_norm, order_fft=order_fft,
                                                              filter_wn=filter_wn, norm_x_excl_receivers = norm_x_excl_receivers, fft_size_eq_time=fft_size_eq_time, 
                                                              norm_each_time_domain=norm_each_time_domain)

    test_y_hat_op = Arc_model.predict(pred_data)
    
    return pred_data, pred_y, test_y_hat_op, string

def two_boundary_profile(ax, x_source, h_each, origin = [0, 5], model_size=[20,50], del_=0.25, values=[1,2]):
    x_coord = np.arange(0,model_size[1], del_) + origin[1]
    z_coord = np.arange(0,model_size[0], del_) + origin[0]
    model = np.ones([int(i/del_) for i in model_size]) * values[0]
    h_coord = np.interp(x_coord, x_source, h_each)    
    #print(x_coord, z_coord, h_coord)
    ax.plot(x_coord, h_coord)
    for i,x in enumerate(x_coord):
        h = h_coord[i]
        temp = model[:,i]
        idx = z_coord>=h
        temp[idx]=values[1]
        model[:,i]=temp
        
    return model
    #plt.plot(x_coord, h_coord)
    
def ps_result_plot(ax, ps_wave_summary, x_source, h_each, plot_case='vs'):
    c_limits=[0,2000]
    cmap_style='gist_earth_r'

#x_source = np.array([-1,11,23,35,47])+2+5
#h_each = ps_wave_summary['h_mean']
#plot_case = 'vs'

    assert plot_case in ['vp', 'vs']
    if plot_case == 'vp':
        values = [ps_wave_summary['v_p1'], ps_wave_summary['v_p2']]
    elif plot_case == 'vs':
        values = [ps_wave_summary['v_s1'], ps_wave_summary['v_s2']]

    model = two_boundary_profile(ax, x_source, h_each, model_size=[20,50], del_=0.25, values = values)
#print(values)
    ax.imshow(model,cmap=plt.get_cmap(cmap_style), vmin=c_limits[0], vmax=c_limits[1], extent=[5,55,20,0])
#model.shape

def get_raw_lisousi(prof, to_files, file_ids, y_m, offset_x_m, lisousi_setting):
    
    nointeg_filter = lisousi_setting['nointeg_filter']
    filter_param_dict = lisousi_setting['filter_param_dict']
    taper_param_dict = lisousi_setting['taper_param_dict']
    conv_opt = lisousi_setting['conv_opt']
    n_pad = lisousi_setting['n_pad']
    
    data = lisousi.raw_data(to_files, file_ids, y_m, name=f"raw")
    series = data.data_array
    raw_set=[series, prof]

    y_m=data.y_m
    offset_m = (offset_x_m**2+y_m**2)**0.5
    model_param={'offset_m':offset_m}
    
    conv1 = lisousi.corrected_lisousi(series, model_param, nointeg_filter, filter_param_dict, 
                  taper_param=taper_param_dict, 
                  direct_wave=True, del_t = 1/1000, conv_opt=conv_opt,
                  n_pad=n_pad, for_verbose=False)
    lisousi_set=[conv1, prof]
    return raw_set, lisousi_set

def plot_waveforms(ax, color, array, scale_factor=3, normalization='overall'):
    #c_limits=[0,2000]
    #cmap_style='gist_earth_r'
    sensor_distance=np.arange(0, 24*2, 1*2)+5+2
    last_shape_dim=0
    upto=300
    skip_index=None
    #scale_val=3
    norm_max = np.max(np.abs(array))
    
    scale_val=scale_factor/norm_max
    waveform = array
    #axs[n_row,0].set_title("n ")
    for i,dis in enumerate(sensor_distance):
        #print(waveform)
        if skip_index is not None:
            if i in skip_index:
                continue
        if normalization == 'overall':
            ax.plot(dis+waveform[i,:upto,last_shape_dim]*scale_val,range(len(waveform[i,:upto,last_shape_dim])), color=color, linewidth=0.85)#.shape[1]))
        elif normalization == 'each_abs_max':
            scale_val = scale_factor/np.max(np.abs(waveform[i,:,last_shape_dim]))
            ax.plot(dis+waveform[i,:upto,last_shape_dim]*scale_val,range(len(waveform[i,:upto,last_shape_dim])), color=color, linewidth=0.85)#.shape[1]))
        elif normalization == 'each_max':
            scale_val = scale_factor/np.max((waveform[i,:,last_shape_dim]))
            ax.plot(dis+waveform[i,:upto,last_shape_dim]*scale_val,range(len(waveform[i,:upto,last_shape_dim])), color=color, linewidth=0.85)#.shape[1]))
        else:
            raise ValueError

def plot_each(ax, series, norm_each=False, title = 'raw'):
    if norm_each:
        waveforms_t_only = series
        min_arr = np.min(np.abs(waveforms_t_only), axis = (-1), keepdims=True)
        max_arr = np.max(np.abs(waveforms_t_only), axis = (-1), keepdims=True)
        waveforms_t_only=(waveforms_t_only - min_arr)/(max_arr-min_arr)
        series = waveforms_t_only
        scale_val=1
    else:
        norm_max = np.max(np.abs(series))
        scale_val=scale_factor_plt/norm_max
        
    plots.plot_waveform_horizontal(ax, series[...,np.newaxis], sensor_distance=np.arange(0, 24*2, 1*2)+2, last_shape_dim=0, upto=-1, 
                               scale_val=scale_val, log_fft=False, xlabel=True, ylabel=True)
    ax.set_xlim([0, 50])
    ax.set_ylim([500,0])

def plot_fig(prof, to_files, file_ids, y_m, offset_x_m, lisousi_sett, norm_each=True):
    n_data = len(file_ids)
    fig,axs = plt.subplots(2,n_data+1, figsize=[(n_data+1)*3,5.5])
    scale_factor_plt = 5

    for i, file_id in enumerate(file_ids):
        raw_s, lis_s = get_raw_lisousi(prof, to_files, [file_id], y_m, offset_x_m, lisousi_sett)        
        ax = axs[0,i]
        series = raw_s[0]
        plot_each(ax, series, norm_each=norm_each, title = 'raw')

        ax = axs[1,i]
        series = lis_s[0]
        plot_each(ax, series, norm_each=norm_each, title = 'lis')
        

    raw_s, lis_s = get_raw_lisousi(prof, to_files, file_ids, y_m, offset_x_m, lisousi_sett)        
    ax = axs[0,n_data]
    series = raw_s[0]
    plot_each(ax, series, norm_each=norm_each, title = 'raw')
    
    ax = axs[1,n_data]
    series = lis_s[0]
    plot_each(ax, series, norm_each=norm_each, title = 'lis')
    
    plt.tight_layout()
    plt.show()

def downsample_waveform(waveform, downsample_to):
    org_len = waveform.shape[-1]
    assert org_len/downsample_to == int(org_len/downsample_to)
    take_every = int(org_len/downsample_to)
    if take_every != 1:
        print(f"Downsampling from {org_len} to {downsample_to}; taking every {take_every} data")
    downsampled = waveform[..., ::take_every]
    assert downsampled.shape[-1] == downsample_to, f"ERROR: {downsampled.shape[-1]}!={downsample_to}"
    return downsampled