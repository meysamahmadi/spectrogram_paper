import modules.Models_classes_v2_Feb14 as model_classes_1
import modules.Models_classes_v3_Mar28 as model_classes_2
import modules.Models_classes_v4_Jul11 as model_classes_3

def models_before(model_id):
    # Default Values
    aug_default = True  #Using default aug_function defined in preprocessing_np_v5; if False, uses augmentation_funciton_manual in the same py file
    filter_wn = [10,100]
    norm_each_time_domain = False
    fft_option = 'abs_angle'
    fft_size_eq_time = True 
    
    ## Load saved (if have add later)
    to_h5 = r'E:\ARC_Results\Model_weights\1_June23\\'#r'F:\V_Tech Semesters\MS Thesis\Jupyter_MS\Model_Architecture\New_Data\March18_model_weights\\' 
    h5_file=r'nan'#model_weights20240318_131455_ARC_multiple_input_2Dense_22_inputs_freq.h5'
        
    
    if model_id == 1:
        model_class=model_classes_1.vantassel_et_al_2022(input_shape=(24,1000,1), output_shape=(20,50), fft_option='none')
        h5_file = 'model_weights20240620_232856_ARC_vantassel_et_al_2022.h5'
        fft_option = 'none'
    elif model_id == 2:
        # Function_Parameters
        model_class=model_classes_1.multiple_input_2Dense(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        h5_file = 'model_weights20240620_233213_ARC_multiple_input_2Dense.h5'
        
    elif model_id == 3:
        # Function_Parameters
        model_class=model_classes_1.multiple_input_freq_domain(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        h5_file = 'model_weights20240623_101109_ARC_multiple_input_freq_domain.h5'
        
    elif model_id == 4:
        # Function_Parameters
        model_class=model_classes_1.multiple_input_22_inputs_freq(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        h5_file = 'model_weights20240623_101320_ARC_multiple_input_22_inputs_freq.h5'
        
        
    elif model_id == 5:
        # Function_Parameters
        model_class=model_classes_1.multiple_input_22_inputs_unequal_fft_size(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, rfft_n=[1,501])
        h5_file = 'model_weights20240620_233843_ARC_multiple_input_22_inputs_unequal_fft_size.h5'
 
    elif model_id == 6:
        # Function_Parameters
        aug_default = True
        model_class=model_classes_1.multiple_input_22_inputs(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        filter_wn=[10,100]
        h5_file = 'model_weights20240620_234701_ARC_multiple_input_22_inputs.h5'
        
    elif model_id == 7:
        # Function_Parameters
        aug_default = True
        model_class=model_classes_1.multiple_input_22_inputs(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        filter_wn=[20,80]
        h5_file = 'model_weights20240620_233608_ARC_multiple_input_22_inputs.h5'
        
    elif model_id == 8:
        # Function_Parameters
        aug_default = True
        model_class=model_classes_1.multiple_input_22_inputs(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        filter_wn=[20,60]
        h5_file = 'model_weights20240620_233735_ARC_multiple_input_22_inputs.h5'
        
    else:
        raise Exception("model id not found")

    return model_class, fft_option, aug_default, filter_wn,  fft_size_eq_time, norm_each_time_domain, [to_h5, h5_file]


def models_June18(model_id):
    # Default Values
    aug_default = True  #Using default aug_function defined in preprocessing_np_v5; if False, uses augmentation_funciton_manual in the same py file
    filter_wn = [10,100]
    norm_each_time_domain = False
    fft_option = 'abs_angle'
    fft_size_eq_time = True 
    
    ## Load saved (if have add later)
    to_h5 = r'E:\ARC_Results\Model_weights\1_June23\\'#r'F:\V_Tech Semesters\MS Thesis\Jupyter_MS\Model_Architecture\New_Data\March18_model_weights\\' 
    h5_file=r'nan'#model_weights20240318_131455_ARC_multiple_input_2Dense_22_inputs_freq.h5'
        
    if model_id == 1:
        aug_default = False
        model_class=model_classes_2.multiple_input_24_inputs_norm(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, fft_scale=1000.0,
                                                        name = 'June18_24_norm_pad')
        norm_each_time_domain=True
        h5_file = 'model_weights20240622_145715_ARC_June18_24_norm_pad.h5'
        
    elif model_id == 2:
        # Function_Parameters
        aug_default = True
        model_class=model_classes_2.multiple_input_24_inputs_norm(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, fft_scale=1000.0,
                                                        name = 'June18_24_norm_old_pad')
        norm_each_time_domain=True
        h5_file = 'model_weights20240623_100552_ARC_June18_24_norm_old_pad.h5'

    elif model_id == 3:
        aug_default = False
        model_class=model_classes_2.multiple_input_22_inputs_norm(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, fft_scale=1000.0,
                                                        name = 'June18_22_norm_pad')
        norm_each_time_domain=True
        h5_file = 'model_weights20240623_100127_ARC_June18_22_norm_pad.h5'
        
    elif model_id == 4:
        # Function_Parameters
        aug_default = True
        model_class=model_classes_2.multiple_input_22_inputs_norm(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, fft_scale=1000.0,
                                                        name = 'June18_22_norm_old_pad')
        norm_each_time_domain=True
        h5_file = 'model_weights20240623_100826_ARC_June18_22_norm_old_pad.h5'
        
    elif model_id == 5:
        # Function_Parameters
        aug_default = False
        model_class=model_classes_2.multiple_input_22_inputs_norm(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True, fft_scale=1000.0,
                                                        name = 'June18_22_no_norm_new_pad')
        norm_each_time_domain=False
        h5_file = 'model_weights20240623_100948_ARC_June18_22_no_norm_new_pad.h5'
        
    else:
        raise Exception("model id not found")

    return model_class, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, [to_h5, h5_file]

def models_July11(model_id):
    # Default Values
    aug_default = True  #Using default aug_function defined in preprocessing_np_v5; if False, uses augmentation_funciton_manual in the same py file
    filter_wn = [10,100]
    norm_each_time_domain = False
    fft_option = 'abs_angle'
    fft_size_eq_time = True 
    time_upto, dc_correction, cosine_taper_ms = None, True, 20
    
    ## Load saved (if have add later)
    to_h5 = r'E:\ARC_Results\Model_weights\2_July14\\'#r'F:\V_Tech Semesters\MS Thesis\Jupyter_MS\Model_Architecture\New_Data\March18_model_weights\\' 
    h5_file=r'nan'#model_weights20240318_131455_ARC_multiple_input_2Dense_22_inputs_freq.h5'
    
    if model_id == 1:
        # Function_Parameters
        model_class=model_classes_1.multiple_input_22_inputs(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        filter_wn=[10,100]
        h5_file = '20240712_002903_ARC_multiple_input_22_inputs.h5'
    elif model_id == 2:
        # Function_Parameters
        aug_default = False
        model_class=model_classes_1.multiple_input_22_inputs(input_shape=(24,1000,3), output_shape=(20,50), 
                                                        fft_option='abs_angle',
                                                        coeff=4, coeff_2=4, input_3_opt=True)
        filter_wn=[10,100]
        h5_file = '20240712_003141_ARC_multiple_input_22_inputs.h5'
        
    elif model_id == 3:
        model_class=model_classes_3.multiple_input_22_inputs_time_abs(input_shape=(24,1000,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=4, coeff_2=4, 
                                                        name = 'July11_22_time_abs_old_aug_old_prop')
        time_upto, dc_correction, cosine_taper_ms = None, False, 0
        fft_option = 'time_abs'
        h5_file = '20240712_003540_ARC_multiple_input_22_inputs_time_abs.h5'
    elif model_id == 4:
        model_class=model_classes_3.multiple_input_22_inputs_time_abs(input_shape=(24,1000,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=4, coeff_2=4, 
                                                        name = 'July11_22_time_abs_old_aug_new_prop')
        fft_option = 'time_abs'
        h5_file = '20240712_003805_ARC_multiple_input_22_inputs_time_abs.h5'
    elif model_id == 5:
        model_class=model_classes_3.multiple_input_22_inputs_time_abs(input_shape=(24,1000,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=4, coeff_2=4, 
                                                        name = 'July11_22_time_abs_new_aug_new_prop')
        aug_default = False
        fft_option = 'time_abs'
        h5_file = '20240712_003928_ARC_multiple_input_22_inputs_time_abs.h5'

    elif model_id == 6:
        aug_default = False
        fft_option = 'time_abs'
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=4, coeff_2=4,
                                                        name = 'June18_22_smaller_500')
        fft_size_eq_time=False
        h5_file = '20240712_010509_ARC_multiple_input_22_inputs_unequal_fft_size_time_abs.h5'
    
    elif model_id == 7:
        aug_default = False
        fft_option = 'time_abs'
        time_upto = None
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,1000,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=4, coeff_2=4,
                                                        name = 'June18_22_smaller_1000')
        fft_size_eq_time=False
        h5_file = 'nan.h5'
        
    elif model_id == 8:
        aug_default = True
        fft_option = 'time_abs'
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=1, coeff_2=1,
                                                        name = 'June18_22_smaller_500_div4')
        fft_size_eq_time=False
        h5_file = '20240715_154306_ARC_June18_22_smaller_500_div4.h5'
    elif model_id == 9:
        aug_default = False
        fft_option = 'time_abs'
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=1, coeff_2=1,
                                                        name = 'June18_22_smaller_500_div4_manual')
        fft_size_eq_time=False
        h5_file = '20240715_154440_ARC_June18_22_smaller_500_div4_manual.h5'
    elif model_id == 10:
        aug_default = True
        fft_option = 'time_abs'
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=2, coeff_2=2,
                                                        name = 'June18_22_smaller_500_div2')
        fft_size_eq_time=False
        h5_file = '20240715_154544_ARC_June18_22_smaller_500_div2.h5'
    elif model_id == 11:
        aug_default = False
        fft_option = 'time_abs'
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=2, coeff_2=2,
                                                        name = 'June18_22_smaller_500_div2_manual')
        fft_size_eq_time=False
        h5_file = '20240715_154625_ARC_June18_22_smaller_500_div2_manual.h5'
        
    elif model_id == 12:
        aug_default = True
        fft_option = 'time_abs'
        filter_wn = [20,50]
        time_upto = 500
        model_class=model_classes_3.multiple_input_22_inputs_2t_f_size_time_abs(input_shape=(24,time_upto,2), output_shape=(20,50), 
                                                        fft_option='time_abs',
                                                        coeff=1, coeff_2=1,
                                                        name = 'June18_22_smaller_500_div4_20_50')
        fft_size_eq_time=False
        h5_file = '20240715_155019_ARC_June18_22_smaller_500_div4_20_50.h5'
    else:
        raise Exception("model id not found")

    return model_class, fft_option, aug_default, filter_wn,  fft_size_eq_time, norm_each_time_domain, [to_h5, h5_file], time_upto, dc_correction, cosine_taper_ms