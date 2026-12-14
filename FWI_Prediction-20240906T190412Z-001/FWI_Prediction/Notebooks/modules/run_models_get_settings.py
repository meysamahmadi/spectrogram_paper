# Combine run_models_v2 and v3; also connects tensorflow and pytorch

def get_model_settings(model_id, system='tf', **kwargs):
    if system == 'tf':
        import tensorflow as tf
        import modules.run_models_v2 as run_models_v2
        import modules.run_models_v3 as run_models_v3
    elif system == 'torch':
        raise Exception("NOT READY")
    else:
        raise ValueError
        
    time_upto, dc_correction, cosine_taper_ms = None, False, 0
    norm_x_excl_receivers = []
    
    model_set = model_id//100
    model_in = (model_id//1)%100
    
    if model_set==0:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc = run_models_v2.models_before(model_in)
    elif model_set == 1:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc = run_models_v2.models_June18(model_in)
    elif model_set == 2:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms = run_models_v2.models_July11(model_in)
    elif model_set == 3:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms, norm_x_excl_receivers = run_models_v3.models_July17(model_in, kwargs.get('batch_size'), kwargs.get('lr'))
    else:
        raise Exception("ERROR: model_id not found")
    return model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms, norm_x_excl_receivers

def get_model_settings_Aug2424(model_id, system='tf', **kwargs):
    if system == 'tf':
        import tensorflow as tf
        import modules.run_models_v2 as run_models_v2
        import modules.run_models_v3 as run_models_v3
    elif system == 'torch':
        raise Exception("NOT READY")
    else:
        raise ValueError
    
    model_set = model_id//100
    model_in = (model_id//1)%100
    
    if model_set==0:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc = run_models_v2.models_before(model_in)
    elif model_set == 1:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc = run_models_v2.models_June18(model_in)
    elif model_set == 2:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms = run_models_v2.models_July11(model_in)
    elif model_set == 3:
        model_class_, fft_option, aug_default, filter_wn, fft_size_eq_time, norm_each_time_domain, loc, time_upto, dc_correction, cosine_taper_ms, norm_x_excl_receivers = run_models_v3.models_July17(model_in, kwargs.get('batch_size'), kwargs.get('lr'))
    else:
        raise Exception("ERROR: model_id not found")
    return model_class_

