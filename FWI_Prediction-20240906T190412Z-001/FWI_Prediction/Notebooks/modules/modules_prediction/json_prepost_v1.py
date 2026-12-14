#Requirment: In a folder, with a subfolder - Saved_Models, Profiles, modules(optional)

#v2_added skip_source_waveform_list, v4 used now, added_summary print of each files
# Includes residual plots
# Added safe_mode for loading in Computer (some chance only not guarenteed, however make sure it is false for frontera (TF 2.1.1)
#Sept 26_ Added csv creator

#v3 Nov18: Added load_models_each_Dataset 
#v5 Mar8: Readjusted for classes (new methods)
#v5: filter_n_profile = None, store_n_profiles_test=False

#TO DO take MAE, and all calculation from model run, and merge this into error_load.py file

import json, copy
import numpy as np
import pandas as pd
from datetime import datetime
import os
import time
import modules.modules_prediction.Load_models_plot_error_mult_v6 as load_model
from tensorflow.python.keras.utils.layer_utils import count_params  

def get_params(key):
    params = {'JSON_ready_to_load_status_version':
                  1.0, #To check if all the load_status are upto date.
              'assert_key_val': 
                  {'vs_before_utils': False,
                  'model_sett': {'y_lim': 60, 'del_y': 0.25, 'z_lim': 25, 'del_z': 0.25},
                  'pooling_sett': {'kernel_size_2d': [4, 4], 'method': 'mean'}, 
                  'trunc_sett': {'start_y': 5, 'end_y': 55, 'start_z': 0, 'end_z': 20},
                  'filter_n_profile': None,
                  'directory_train': '/projects/genfwiml/models_with_waveforms/training',
                  'directory_test': '/projects/genfwiml/models_with_waveforms/testing',
                  'directory_val': '/projects/genfwiml/models_with_waveforms/validation',
                  'epochs': 60,
                  #'lr_name': 's3_002_10_r01',
                  #'batch_size': 16,
                  'norm_x': {'norm': True, 'max': 'max_abs', 'min': 0},
                  'norm_x_fft': {'norm': False}, 'norm_vs': {'norm': False},                  
                 },
            'get_keys': 
              ['model_id','model_mainname', 'MAE', 'RMSE', 'r2', 'MAPE', 'func_name', 'fft_option', 'func_params',# 'input_shape', 'output_shape',
                'n_params', r'aug_default_used?', 'aug_flag_dict', "optimizer_name",
                'vs_before_utils', 'time_upto', 'dc_correction',
                'cosine_taper_ms', 'filter_wn', 'order_filter', 'order_fft', 'order_norm', 
                "fft_size_eq_time", "norm_each_time_domain", "norm_x_excl_receivers", "n_train_val_text",
                'time(hr)', 'date_complete', 'acc_16', 'status_version', 'status', 'status_date'],
              'crucial_params':
                  ['model_mainname', 'model_id', 'fft_option', 'filter_wn', 'fft_size_eq_time', 'norm_each_time_domain', 'norm_x_excl_receivers', 'acc_16',
                   'time_upto', 'norm_x', 'norm_x_fft', 'norm_vs', 'dc_correction', 'cosine_taper_ms', 'order_filter', 'order_norm', 'order_fft', 
                   'vs_before_utils', 'model_sett', 'pooling_sett', 'trunc_sett'],
              'info_params' : 
                  ['file_name', 'func_params'],
              'aug_flag_dict_default':
                  {'hz_flip':1, 'neg_waveform':1, 'zero_pad':1, 'noise':1, 'ranm_filter':0},
              
             }

    return params[key]
   

def get_json_format(to_latest_json_file, na_val = 'JSON_NA'):
    with open(to_latest_json_file, 'r') as f:
        val = json.load(f)
    
    json_format = copy.deepcopy(val)

    # Removing dict format for get_json_format
    val['preprocessing_params']['norm_x'] = na_val
    val['preprocessing_params']['norm_x_fft'] = na_val
    val['preprocessing_params']['norm_vs'] = na_val
    val['preprocessing_params']['model_sett'] = na_val
    val['preprocessing_params']['pooling_sett'] = na_val
    val['preprocessing_params']['trunc_sett'] = na_val
    val['model_data']['aug_flag_dict'] = na_val
    
    #print(val)
    for key in val.keys():
        #print(key)
        val_2 = val[key]
        if not isinstance(val_2, dict):
            json_format[key] = na_val
        else:
            for key_2 in val_2.keys():
                val_3 = val_2[key_2]
                if not isinstance(val_3, dict):
                    json_format[key][key_2] = na_val
                else:
                    for key_3 in val_3.keys():
                        val_4 = val_3[key_3]
                        if isinstance(val_4, dict):
                            raise ValueError
                        else:
                            json_format[key][key_2][key_3] = na_val

    #Default_values if "KEY NOT AVAILABLE IN JSON FILES (OLD FILES), list all that might be missing.
    #aug_flag_dict_default = {'hz_flip':1, 'neg_waveform':1, 'zero_pad':1, 'noise':1, 'ranm_filter':0}
    #Note you need to replace this after getting the path of the json_dict
    
    json_format['model_data']['fft_option'] = 'time_abs'
    json_format['preprocessing_params']['time_upto'] = 'None' #None (None had issues with json)
    json_format['preprocessing_params']['dc_correction'] = False
    json_format['preprocessing_params']['cosine_taper_ms'] = 0
    json_format['preprocessing_params']['order_filter'] = 1
    json_format['preprocessing_params']['order_norm'] = 2
    json_format['preprocessing_params']['order_fft'] = 3
    json_format['model_data']['aug_flag_dict'] = 'replace_with_aug_default' # Not dictionary for proper path later
    json_format['model_data']['norm_x_excl_receivers'] = []
    json_format['model_data']['filter_wn'] = [10,100]
    json_format['model_data']['fft_size_eq_time'] = False
    json_format['model_data']['norm_each_time_domain'] = False
    json_format['model_train']['acc_16'] = 'To Generate'

    return json_format

def get_summary_csv_from_json(json_dict, summary=None, idx=None, get_keys=[]):
    # Was used before for laoding model, but now decided to load directly from json file, so will only used to get_summary
    assert_key_val = get_params('assert_key_val')
    
    n_assert = 0
    val = json_dict
    if summary is not None:
        assert idx is not None and get_keys is not None
        
    for key in val.keys():
        #print(key)
        val_2 = val[key]
        n_assert = assert_checks(assert_key_val, key, val_2, n_assert)
        if key in get_keys and summary is not None:
            summary.loc[idx, key] = str(val_2)

        if isinstance(val_2, dict):
            for key_2 in val_2.keys():
                val_3 = val_2[key_2]
                n_assert = assert_checks(assert_key_val, key_2, val_3, n_assert)
                if key_2 in get_keys and summary is not None:
                    summary.loc[idx, key_2] = str(val_3)

                if isinstance(val_3, dict):
                    for key_3 in val_3.keys():
                        val_4 = val_3[key_3]
                        n_assert = assert_checks(assert_key_val, key_3, val_4, n_assert)
                        if key_3 in get_keys and summary is not None:
                            summary.loc[idx, key_3] = str(val_4)
    if summary is not None:
        summary.loc[idx, 'n_assert'] = n_assert
        return summary

def get_summary_csv_from_json_folders(to_info_folder, info_folder_location_type=1):    
    
    get_keys = get_params('get_keys')
    
    idx=0
    columns = ['file_name']
    columns.extend(get_keys)
    columns.extend(['n_assert'])
    summary = pd.DataFrame(columns=columns)
        
    for folder in os.listdir(to_info_folder):
        if info_folder_location_type == 1:
            if not folder.endswith('.json'):
                continue
            else:
                to_json_file_raw = os.path.join(to_info_folder,folder,'jsons_1.0','info.json')
                if not os.path.exists(to_json_file_raw):
                    to_json_file_raw = os.path.join(to_info_folder,folder,'model_train','jsons_1.0','info.json')
        else:
            if folder.endswith('.json'):
                folder = folder[:-5]
                to_json_file_raw = os.path.join(to_info_folder,f"{folder}.json")
            else:
                continue
        
        summary.loc[idx,columns] = 'PD_NA'
        summary.loc[idx, 'file_name'] = folder
        with open(to_json_file_raw, 'r') as f:
            val = json.load(f)
        summary = get_summary_csv_from_json(val, summary, idx, get_keys)
        idx+=1
    return summary
    
def assert_checks(assert_dict, key_id, val_act, assert_n):
    if key_id in assert_dict.keys():
        val = assert_dict[key_id]
        assert val == val_act, f"{key_id}:{val}!-{val_act}"
        assert_n+=1
    return assert_n

def check_key_val(raw_dict, key, if_NA_val = "NA", if_exists_val=None):
    if key in raw_dict.keys():
        if if_exists_val is None:
            return str(raw_dict[key])
        else:
            return if_exists_val
    else:
        return if_NA_val

def get_leaves_paths_dict(d, parent_key=()):
    leaves_paths = {}
    dict_paths = {}  # Will search for leaves_path (exact path), if not will search trial_2_values.
    repeated_keys = []
    for k, v in d.items():
        new_key = parent_key + (k,)  # Create the path as a tuple
        if isinstance(v, dict):  # If the value is a dictionary, recurse
            leaves_paths_loop = get_leaves_paths_dict(v, new_key)
            leaves_paths.update(leaves_paths_loop)
        else:  # If it's a leaf, add to the dictionary
            leaves_paths[new_key] = v
            if k in dict_paths.keys():
                repeated_keys.append(k)
            dict_paths[new_key[-1]] = new_key
    return leaves_paths

def get_leaves_paths(d, parent_key=()):
    dict_paths = {}  # Will search for leaves_path (exact path), if not will search trial_2_values.
    repeated_keys = []
    leaves_paths =  get_leaves_paths_dict(d)

    for new_key in leaves_paths.keys():
        k = new_key[-1]
        if k in dict_paths.keys():
            repeated_keys.append(k)
        dict_paths[k] = new_key
    return leaves_paths, dict_paths, repeated_keys

def get_latest_processed_json_and_leaves_path(json_format_dict):
    json_processed = copy.deepcopy(json_format_dict)
    
    aug_flag_dict_default = get_params('aug_flag_dict_default')
    leaf_paths_processed, dict_paths_proc, repeated_proc = get_leaves_paths(json_format_dict)  #Used later (processing and checks)

    path = dict_paths_proc['aug_flag_dict']
    value = dict_get_value_from_path(json_processed, path) #Might get Key error

    if value == 'replace_with_aug_default':
        value = aug_flag_dict_default
    dict_set_value_from_path(json_processed, path, value)  #Should not be of any error


    #json_processed['aug_flag_dict'] = aug_flag_dict_default
    return json_processed, leaf_paths_processed, dict_paths_proc, repeated_proc
    
def dict_get_value_from_path(dict_, path):
    for key in path:
        dict_ = dict_[key]
    return dict_

def dict_set_value_from_path(dict_, path, value):
    for key in path[:-1]:  # Traverse through the dictionary except the last key
        if key not in dict_:
            raise KeyError(f"Path does not exist: {' -> '.join(path[:path.index(key)+1])}")
        dict_ = dict_[key]  # Move to the next level of the dictionary
    if path[-1] not in dict_:
        raise KeyError(f"Path does not exist: {' -> '.join(path)}")
    dict_[path[-1]] = value  # Assign the value to the final key

def dict_pop_value_from_path(dict_, path):
    try:
        for key in path[:-1]:  # Traverse through the dictionary except the last key
            dict_ = dict_[key]
        return dict_.pop(path[-1])  # Pop the value using the last key
    except KeyError:
        raise KeyError(f"Path does not exist: {' -> '.join(path)}")

def get_value_from_json_from_path(key, json_processed, dict_paths_proc):
    path = dict_paths_proc[key]
    proc_value = dict_get_value_from_path(json_processed, path) #Might get Key error
    return proc_value

def load_params_from_json(json_processed, leaf_paths_processed, dict_paths_proc):
    
    file_name =  get_value_from_json_from_path('model_mainname', json_processed, dict_paths_proc)
    model_id =  get_value_from_json_from_path('model_id', json_processed, dict_paths_proc)
    norm_x =  get_value_from_json_from_path('norm_x', json_processed, dict_paths_proc)
    norm_x_fft =  get_value_from_json_from_path('norm_x_fft', json_processed, dict_paths_proc)
    norm_vs =  get_value_from_json_from_path('norm_vs', json_processed, dict_paths_proc)
    read_file_dtype =  get_value_from_json_from_path('read_file_dtype', json_processed, dict_paths_proc)
    fft_option =  get_value_from_json_from_path('fft_option', json_processed, dict_paths_proc)
    filter_wn =  get_value_from_json_from_path('filter_wn', json_processed, dict_paths_proc)
    fft_size_eq_time =  get_value_from_json_from_path('fft_size_eq_time', json_processed, dict_paths_proc)
    norm_each_time_domain =  get_value_from_json_from_path('norm_each_time_domain', json_processed, dict_paths_proc)
    time_upto =  get_value_from_json_from_path('time_upto', json_processed, dict_paths_proc)
    dc_correction =  get_value_from_json_from_path('dc_correction', json_processed, dict_paths_proc)
    cosine_taper_ms =  get_value_from_json_from_path('cosine_taper_ms', json_processed, dict_paths_proc)
    norm_x_excl_receivers =  get_value_from_json_from_path('norm_x_excl_receivers', json_processed, dict_paths_proc)
    order_filter =  get_value_from_json_from_path('order_filter', json_processed, dict_paths_proc)
    order_norm =  get_value_from_json_from_path('order_norm', json_processed, dict_paths_proc)
    order_fft =  get_value_from_json_from_path('order_fft', json_processed, dict_paths_proc)
    aug_flag_dict =  get_value_from_json_from_path('aug_flag_dict', json_processed, dict_paths_proc)
    acc_16_df =  get_value_from_json_from_path('acc_16', json_processed, dict_paths_proc)

    model_params = {'norm_x':norm_x,
                    'norm_x_fft':norm_x_fft,
                    'norm_vs':norm_vs,
                    'read_file_dtype':read_file_dtype,
                    'fft_option':fft_option,
                    'filter_wn':filter_wn,
                    'fft_size_eq_time':fft_size_eq_time,
                    'norm_each_time_domain':norm_each_time_domain,
                    'time_upto':time_upto,
                    'dc_correction':dc_correction, 
                    'cosine_taper_ms':cosine_taper_ms, 
                    'norm_x_excl_receivers':norm_x_excl_receivers,
                    'order_filter':order_filter,
                    'order_norm':order_norm,
                    'order_fft':order_fft,       
    }
    return model_id, file_name, model_params, acc_16_df

def get_processed_json_from_raw_no_acc16_verified(json_format, to_json_file_raw, folder, missing_index_csv_check=True, cruc_keys_missing_saved_csv=None):
    
    JSON_ready_to_load_status_version = get_params('JSON_ready_to_load_status_version')
    crucial_params = get_params('crucial_params')
    info_params = get_params('info_params')
    
    with open(to_json_file_raw, 'r') as f:
        json_raw = json.load(f)

    if 'JSON_ready_to_load_status' in json_raw.keys():
        json_raw['JSON_ready_to_load_status'] = {}

    
    # Get the dictionary with leaf paths stored as tuples
    leaf_paths_raw, dict_paths, repeated_raw = get_leaves_paths(json_raw)   #Used in initial_phase for conversion to latest json_file
    
    json_processed, leaf_paths_processed, dict_paths_proc, repeated_proc = get_latest_processed_json_and_leaves_path(json_format)
    #print(json_processed)
    
    path_na_in_raw = []

    crucial_param_series = pd.Series(name=folder)
    crucial_param_flag = pd.Series(name=folder)
    crucial_param_series['file_name']=folder
    crucial_param_series['func_params']= dict_get_value_from_path(json_raw, dict_paths['func_params']) 

    for path_proc in leaf_paths_processed.keys():
        try:
            raw_value = dict_get_value_from_path(json_raw, path_proc) #Might get Key error
            dict_set_value_from_path(json_processed, path_proc, raw_value)  #Should not be of any error
            dict_pop_value_from_path(json_raw, path_proc)
    
        except:
            try:
                last_key = path_proc[-1]
                if last_key in repeated_raw:
                    print(f"{last_key} is one of the repeated_keys in json file, so double check the values")
                new_path = dict_paths[last_key]
                raw_value = dict_get_value_from_path(json_raw, new_path) #Might get Key error
                dict_set_value_from_path(json_processed, path_proc, raw_value)  #Should not be of any error
                dict_pop_value_from_path(json_raw, new_path)
            except:
                #If not found in raw_json_file
                last_key = path_proc[-1]
                if missing_index_csv_check:
                    if last_key in crucial_params or last_key in cruc_keys_missing_saved_csv.columns:                   
                        try:
                            raw_value = cruc_keys_missing_saved_csv.loc[cruc_keys_missing_saved_csv['file_name']==folder, last_key].values[0]
                            if isinstance(raw_value, np.int64):
                                raw_value = int(raw_value)
                            elif isinstance(raw_value, np.bool_):
                                raw_value = bool(raw_value)
                            elif isinstance(raw_value, np.bool_):
                                raw_value = bool(raw_value)
                            elif isinstance(raw_value, str):
                                if raw_value == 'None':
                                    raw_value = None
                                elif raw_value[0] == '[':
                                    try:
                                        raw_value = eval(raw_value)
                                    except:
                                        raw_value = raw_value
                            #elif isinstance(raw_value, pd.NA):
                            #    raw_value = None
                            dict_set_value_from_path(json_processed, path_proc, raw_value)  #Should not be of any error
                            #dict_pop_value_from_path(json_raw, new_path)
                        except Exception as error:
                            print(f"Warning: New files not created due to Error: {error}, due to {path_proc} not found in raw_json files and missing_csv. So using default_value: {leaf_paths_processed[path_proc]}")
                            path_na_in_raw.append(path_proc[-1])
                else:
                    print(f"{path_proc} not found in raw_json files. So using default_value: {leaf_paths_processed[path_proc]}")
                    path_na_in_raw.append(path_proc[-1])

    # List all the remaining paths to 'keys_removed_in_latest_json_v'
    leaf_paths_raw_popped, _, _ = get_leaves_paths(json_raw)
    json_processed['keys_removed_in_latest_json_v'] = str(leaf_paths_raw_popped)
    
    # Do a check before saving flag. make a csv file for all files, that have missing important params
    error_flag = False
    if len(path_na_in_raw)!=0:
        error_flag = True
        #error_files.append(folder)
        
    for key in crucial_params:
        if key in repeated_proc:
            raise ValueError(f"Error: A repeated key: {key} cannot be in crucial params list")
        if key not in dict_paths_proc.keys():
            raise ValueError(f"Error: Key: {key} not in json")
        path = dict_paths_proc[key]
        proc_value = dict_get_value_from_path(json_processed, path) #Might get Key error
        crucial_param_series[key] = proc_value
    
        if key in path_na_in_raw:              
            crucial_param_flag[key] = 'NA'
            NA_flag = False
        else:
            crucial_param_flag[key] = 'FOUND'
    
    # Save this error_file.
    if missing_index_csv_check:
        if error_flag:
            json_processed['JSON_ready_to_load_status'] = {'status_version':JSON_ready_to_load_status_version, 
                                                           'status': '(1/3) NO! crucial params missing',
                                                           'status_date':datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                          }
        else:
            json_processed['JSON_ready_to_load_status'] = {'status_version':JSON_ready_to_load_status_version, 
                                                           'status': '(2/3) NO! acc_16 status not checked',
                                                           'status_date':datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                          }
            
        
    return json_processed, crucial_param_series, crucial_param_flag, error_flag

def save_processed_json_or_get_Arc_model(to_json_processed_file, to_model_weights_root_folder, to_def16_pkl_file, json_format=None, detailed_print=False, detailed_check = True, ready_to_load=False):

    #Two paths:
    #   ready_to_load=True: (i.e. get_processed_json_w_acc16_verified)
    #   we will get_processed_json_w_acc16_verified

    #   ready_to_load=False:
    #      > We need a processed json_w_acc16_verified
    #      > return Arc_model, model_params

    if json_format is None: #If no latest_json_format is not provided, assumed the one in to_json_processed_file is the latest json_format.
        json_format = get_json_format(to_json_processed_file)
    
    crucial_params = get_params('crucial_params')
    curr_status_version = get_params('JSON_ready_to_load_status_version')

    #try: #Transferred outside of the function
    with open(to_json_processed_file, 'r') as f:
        json_processed = json.load(f)

    status_dict = json_processed['JSON_ready_to_load_status']
    if status_dict['status'] == '(3/3) READY TO LOAD' and not ready_to_load:
        print("Already ready to load, skipping")
        return 
    elif status_dict['status'] != '(3/3) READY TO LOAD' and ready_to_load:
        raise Exception(f"Status not ready. Should have been '(3/3) READY TO LOAD', not {status_dict['status']}")

    if detailed_check:
        #Checks:
        #1) assert values
        get_summary_csv_from_json(json_processed, summary=None) #Perform assert checks
        
        _, leaf_paths_processed, dict_paths_proc, repeated_proc = get_latest_processed_json_and_leaves_path(json_format)
        
        #2) Check the values of crucial params
        for key in crucial_params:
            if key in repeated_proc:
                raise ValueError(f"Error: A repeated key: {key} cannot be in crucial params list")
            if key not in dict_paths_proc.keys():
                raise ValueError(f"Error: Key: {key} not in json")
            path = dict_paths_proc[key]
            proc_value = dict_get_value_from_path(json_processed, path) #Might get Key error
            if proc_value == 'JSON_NA':
                raise ValueError(f"Error: A crucial param, {key} have invalid value.")
        
        #3) Check for status
        status_dict = json_processed['JSON_ready_to_load_status']
        assert status_dict['status_version'] == curr_status_version, f"status_dict['status_version'] (status_dict['status_version'])!= {curr_status_version}"
        if not ready_to_load:
            assert status_dict['status'] == '(2/3) NO! acc_16 status not checked', status_dict['status'] 
        
    #try:
    #4) get model_params
    model_id, file_name, model_params, acc_16_df = load_params_from_json(json_processed, leaf_paths_processed, dict_paths_proc)
    model_class = load_model.load_Arc_model_w_verification(model_id, model_params)
    model_in_function = model_class.model
    Arc_model = model_in_function()
    
    #5) get predictions on default_16
    h5_file=f"{file_name}.h5"
    print("Model_id: ",model_id)

    to_model = load_model.search_path(to_model_weights_root_folder, h5_file, n_dir_search=3)
    
    if to_model is None: #Search for newer version
        h5_file=f"{file_name}.weights.h5"
        to_model = load_model.search_path(to_model_weights_root_folder, h5_file, n_dir_search=3)
        
    if to_model is None:
        raise Exception(f"Error: Model file: {h5_file}, not found")

    print('NAME: ', h5_file)
    Arc_model.load_weights(to_model)
    if detailed_print:
        print(Arc_model.summary())   

    # except:
    #     print("ERROR: LOADING MODEL, maybe outdated tf")
    #     return
    
    #5) Verify the function parameters
    func_params =  get_value_from_json_from_path('func_params', json_processed, dict_paths_proc)
    assert func_params == model_class.params, f"{func_params} != {model_class.params}" 
    input_shape =  get_value_from_json_from_path('input_shape', json_processed, dict_paths_proc)
    assert input_shape == list(model_class.input_shape), f"{input_shape} != {list(model_class.input_shape)}" 
    output_shape =  get_value_from_json_from_path('output_shape', json_processed, dict_paths_proc)
    assert output_shape == list(model_class.output_shape), f"{output_shape} != {list(model_class.output_shape)}" 
    n_params =  get_value_from_json_from_path('n_params', json_processed, dict_paths_proc)
    assert n_params == count_params(Arc_model.trainable_weights), f"{n_params} != {count_params(Arc_model.trainable_weights)}" 

    ## TESTING THE LOADED MODEL
    zero_pad = 0
    acc_16 = load_model.get_default_predictions(Arc_model, to_def16_pkl_file, zero_pad, **model_params, detailed_print=detailed_print)

    if not ready_to_load:
        if len(acc_16_df)==0 or acc_16_df == 'To Generate':
            # If no acc_16, load it.
            print("WARNING: acc_16 set used to verify the model loading was generated. make sure it is correct")
            json_processed['JSON_ready_to_load_status'] = {'status_version':curr_status_version, 
                                                           'status': '(3/3) READY TO LOAD',
                                                           'acc_16_status':'Generated',
                                                           'status_date':datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                           }
            json_processed['model_train']['acc_16'] = acc_16    
            
        else:
            # if exists, verify it.
            load_model.verify_Arc_model(acc_16, acc_16_df)
            json_processed['JSON_ready_to_load_status'] = {'status_version':curr_status_version, 
                                                           'status': '(3/3) READY TO LOAD',
                                                           'acc_16_status':'Original_Verified',
                                                           'status_date':datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                                                           }
                   #json_processed['JSON_ready_to_load_status'] = 
        with open(to_json_processed_file, 'w') as json_file:
            json.dump(json_processed, json_file, allow_nan=False)

    else:
        load_model.verify_Arc_model(acc_16, acc_16_df)
        return Arc_model, model_params

    # except Exception as error:
    #     print(f"ERROR: {error}")
