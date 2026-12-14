import modules.Models_classes_v2_Feb14 as model_classes_1
import modules.Models_classes_v3_Mar28 as model_classes_2
import modules.Models_classes_v4_Jul11 as model_classes_3

def models_July17(model_id, batch_size='', lr=''):
    # Default Values
    aug_default = True  #Using default aug_function defined in preprocessing_np_v5; if False, uses augmentation_funciton_manual in the same py file
    filter_wn = [10,100]
    norm_each_time_domain = False
    fft_option = 'abs_angle'
    fft_size_eq_time = True 
    time_upto, dc_correction, cosine_taper_ms = None, True, 20
    norm_x_excl_receivers = []
    
    ## Load saved (if have add later)
    to_h5 = r'E:\ARC_Results\Model_weights\hypertune_July23\\'#r'F:\V_Tech Semesters\MS Thesis\Jupyter_MS\Model_Architecture\New_Data\March18_model_weights\\' 
    h5_file=r'nan'#model_weights20240318_131455_ARC_multiple_input_2Dense_22_inputs_freq.h5'
        
       
    if model_id == 1:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=2, coeff_2=2,
                                                        name = f'def_{batch_size}_{lr}')
        fft_size_eq_time=False
        h5_file = 'folder_model301'

    elif model_id == 2:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs_v2(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs', fft_scale=1000.0,
                                                        coeff=2, coeff_2=2,
                                                        name = f'def2_{batch_size}_{lr}')
        fft_size_eq_time=False
        norm_x_excl_receivers = [11,12]
        h5_file = 'folder_model301'
    elif model_id == 3:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs_v2(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs', fft_scale=1000.0,
                                                        coeff=4, coeff_2=4,
                                                        name = f'def2_{batch_size}_{lr}_4')
        fft_size_eq_time=False
        norm_x_excl_receivers = [11,12]
        h5_file = 'folder_model301'
    elif model_id == 4:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs_v2(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs', fft_scale=1000.0,
                                                        coeff=1, coeff_2=1,
                                                        name = f'def2_{batch_size}_{lr}_1')
        fft_size_eq_time=False
        norm_x_excl_receivers = [11,12]
        h5_file = 'folder_model301'
    elif model_id == 5:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs_v2(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs', fft_scale=1000.0,
                                                        coeff=.5, coeff_2=1,
                                                        name = f'def2_{batch_size}_{lr}_0p5')
        fft_size_eq_time=False
        norm_x_excl_receivers = [11,12]
        h5_file = 'folder_model301'
    else:
        raise Exception("model id not found")
        
    return model_class, fft_option, aug_default, filter_wn,  fft_size_eq_time, norm_each_time_domain, [to_h5, h5_file], time_upto, dc_correction, cosine_taper_ms, norm_x_excl_receivers