import os
#v1 Verified using real and 2d_to_3d data (see #_2Dto3D_April15.ipynb)

import swprocess
import numpy as np
import matplotlib.pyplot as plt
import modules.modules_prediction.pred_plots_v5 as plots

class raw_data():
    def __init__(self, to_files, file_names, y_m=0, trim_end_s=0.999, plots=False, name = None):
        self.y_m = y_m
        self.f_names = [os.path.join(to_files, file_name) for file_name in file_names]
        if name is None:
            self.name = file_names[0]
        else:
            self.name = name
            
        print(self.f_names)
        data = swprocess.Array1D.from_files(self.f_names)
        self.data = data
        if trim_end_s is not None:
            data.trim(trim_end_s-1, trim_end_s)
        
        if plots:
            data.plot()
            data.waterfall()
        
        data_array = data.timeseriesmatrix()     
        self.data_array = data_array[:,:-1]
        
class filter_param():
    def __init__(self, nointeg_filter, filter_param_dict):
        if nointeg_filter is True:
            assert all(key in filter_param_dict for key in ['tshift', 'tfac', 'tlim']), ("Missing important params in filter_param_dict")
        else:
            assert all(key in filter_param_dict for key in ['integshift_filter']), ("Missing important params in filter_param_dict")
        
        self.nointeg_filter=nointeg_filter
        self.filter_param_dict=filter_param_dict
        
class model_taper_param():
    def __init__(self, direct_wave, del_t, model_param, n_pad=1, taperlast=True, tapdel_s=0, tapslo_sm=0, tapsloset=False):
        taper_param_dict = {'taperlast':taperlast,
                            'tapdel_s':tapdel_s,
                            'tapslo_sm':tapslo_sm,
                            'tapsloset':tapsloset,
                           }
        
        if direct_wave or taper_param_dict['tapsloset']:
            assert all(key in model_param for key in ['offset_m']), ("Missing offset_m in model_param")
            self.offset_m = model_param['offset_m']
        
        if not direct_wave:
            assert all(key in model_param for key in ['velocity_ms']), ("Missing velocity_ms in model_param")
            self.velocity_ms = model_param['velocity_ms']
        
        self.n_pad = n_pad
        self.direct_wave = direct_wave
        self.taper_param_dict = taper_param_dict
        self.del_t = del_t

def pad_series(data_array, n_pad, limitlength):
    # n_pad - in the case of Fourier domain processing, the time series is padded with zeroes to factor n of the number of samples of the input series prior to the Fourier transformation 
    
    # Note in lisousi_ARC: pad is reverted to 1 whatsoever, but 1<n_pad<2 check persists.
    
    assert n_pad>=1, ("n_pad must be greater than 1")
    
    if limitlength:
        assert n_pad<2, ("n_pad must be less than 2")
    
    n_len = data_array.shape[1]
    n_recievers = data_array.shape[0]
    n_size = int(n_pad * n_len)
    new_series = np.zeros([n_recievers, n_size])
    new_series[:,-n_len:] = data_array
    
    # If n_limits is True, keep the end values of new_series same as data_array
    if limitlength:
        new_series = new_series[:, :data_array.shape[1]]
    print(n_pad)

    return new_series

def filterresponse(waveform_size, dt, filter_param_class, verbose=False):
    # nointeg_filter - do not derive sample by integration; sample 1/sqrt(t) directly
    # if nointeg_filter:
        # tshift, tlim, tfac
    # else:
        # integshift_filter -- shift time axis by a fraction f of the sampling interval in order to adjust centroid of integration interval 
    
    filter_param_dict = filter_param_class.filter_param_dict
    nointeg_filter=filter_param_class.nointeg_filter
    if nointeg_filter:
        tshift=filter_param_dict['tshift']
        tlim=filter_param_dict['tlim']
        tfac=filter_param_dict['tfac']
        assert tshift >= 0
        assert tlim >= 0
        assert tfac >= 0
        if verbose:
            print ("construct 1/sqrt(t)")
            print(f"Integration sampling in filter: tshift: {tshift}, tlim: {tlim}, tfac: {tfac}")
    else:
        integshift_filter=filter_param_dict['integshift_filter']
        assert 0 <= integshift_filter < 1
        if verbose:
            print ("construct 1/sqrt(t)")
            print(f"No integration sampling in filter: integshift: {integshift_filter} means {integshift_filter*dt}s time shift")

    filter_f = np.zeros([waveform_size])    
    for i in range(waveform_size): 
        if nointeg_filter:
            t=(i+tshift)*dt
            t = tfac * dt if t < (tlim * dt) else t

            filter_f[i]=np.sqrt(1./t)
        else:
                   
            if (i == 0):
                tref=1-integshift_filter
                filter_f[i]=2.*np.sqrt(tref/dt)
            else:   
                tref=(i-integshift_filter)
                filter_f[i]=2.*(np.sqrt(tref+1)-np.sqrt(tref))/np.sqrt(dt)
    return filter_f

def delayed_taper_f(taper_f, model_taper_param_class, preserve_size=True, verbose=True):  
    
    #tapdel -- delay taper function by t seconds
    #tapsloset
    #tapslo -- delay taper by not more than s*offset
    
    taper_param = model_taper_param_class.taper_param_dict
    dt = model_taper_param_class.del_t
    assert taper_f.ndim == 1, ("Taper function must be of size 1*___")
    # Calculate taper delay
    if taper_param['tapsloset']:
        assert taper_param['tapslo_sm']>=0
        taperdelay_s = np.min([taper_param['tapdel_s'], taper_param['tapslo_sm'] * model_taper_param_class.offset_m])
    else:
        taperdelay_s = taper_param['tapdel_s']
    if verbose:
            print(f"Apply taper function with delay: {taperdelay_s}s")
            
    i_delay = int(np.ceil(taperdelay_s/dt))
    delayed_taper = np.ones(len(taper_f)+i_delay)*taper_f[0]
    delayed_taper[-taper_f.shape[0]:]=taper_f
    
    if preserve_size:
        return delayed_taper[:len(taper_f)]
    else:
        return delayed_taper

def point2line_source(series, filter_param_class, model_taper_param_class, conv_opt='time_domain', for_verbose=False):
    # If direct_wave = True; param are offset in m, else it is velocities in m/s
    assert conv_opt in {'time_domain', 'freq_domain', 'default'}, (f"conv_opt: 'time_domain', 'freq_domain', 'default'; provided: {conv_opt}")
    
    if hasattr(model_taper_param_class, 'offset_m'):
        offset_m = model_taper_param_class.offset_m
    
    direct_wave = model_taper_param_class.direct_wave
    del_t = model_taper_param_class.del_t
    n_pad = model_taper_param_class.n_pad
    taperlast = model_taper_param_class.taper_param_dict['taperlast']
    
    if direct_wave: 
        assert offset_m.shape[0] == series.shape[0], ("shape of velocity ms and series does not match")
        print(f"Applying direct wave approximation for travel distance: {offset_m} m")
        scaling_fac = offset_m * np.sqrt(2)
    else:
        velocity_ms = model_taper_param_class.velocity_ms
        assert velocity_ms.shape[0] == series.shape[0], ("shape of velocity ms and series does not match")
        print(f"Applying reflected wave approximation for wave velocity: {velocity_ms} m/s")
        scaling_fac = velocity_ms * np.sqrt(2)

    filt_f = np.zeros_like(series)
    taper_f = np.zeros_like(series)
    
    waveform_size = series.shape[-1]
    
    filt_f = filterresponse(waveform_size, del_t, filter_param_class, verbose=True)
        
    if direct_wave:
        taper_f = filt_f.copy()
    else:
        i = np.array(range(series.shape[1]))*del_t
        taper_f = np.sqrt(i)
    
    taper_f = delayed_taper_f(taper_f, model_taper_param_class)
    
    taper_f = np.ones_like(series)*taper_f[np.newaxis, :]  # Repeating 24 times to make size equal to series
    filt_f = np.ones_like(series)*filt_f[np.newaxis, :]
    #print(taper_f, filt_f)
    
    if not taperlast:
        series = apply_taper(series, taper_f)
        conv = apply_conv_scaling(series, filt_f, scaling_fac, del_t, conv_opt)
        if for_verbose:
            return conv, np.max(np.abs(conv)), taper_f, filt_f
        else:
            return conv, np.max(np.abs(conv))
            
    else:
        conv = apply_conv_scaling(series, filt_f, scaling_fac, del_t, conv_opt)
        #print(conv)
        conv = apply_taper(conv, taper_f)
        if for_verbose:
            return conv, np.max(np.abs(conv)), taper_f, filt_f
        else:
            return conv, np.max(np.abs(conv))

def apply_taper(series, taper_f):
    #print(series, taper_f)
    #print(series*taper_f)
    return series*taper_f

def apply_conv_scaling(series, filt_f, scaling_factor, del_t, filt_opt='time_domain'):
    convresult_all = np.zeros_like(series)
    assert series.shape==filt_f.shape, f"The shape of convolution ({filt_f.shape}) must be of shape of series ({series.shape})"
    
    for i in range(series.shape[0]):
        if filt_opt == 'time_domain':
            if i == 0:
                print("  apply 1/sqrt(t) filter in the time domain")
            convresult = np.convolve(series[i,:], filt_f[i,:])*del_t    #multiplying here and multiplying convresult by this factor results almost same
            #print(f"c{convresult.shape}, {series.shape}, {filt_f.shape}")   #Verified in lisousi also data is truncated
            convresult_all[i,:] = convresult[:len(series[i,:])]
                # Quite confident in this now. With reading code and recreating function (below)
            #convresult_all = np.convolve(series[i,:], filt_f[i,:], 'same')    #multiplying here and multiplying convresult by this factor results almost same
        
        elif filt_opt=='freq_domain':
            if i == 0:
                print("  apply 1/sqrt(t) filter from discrete Fourier transform")
            # Fourier transformation
            scoeff = np.fft.rfft(series[i,:])*del_t
            fcoeff = np.fft.rfft(filt_f[i,:])*del_t
            #print(scoeff)
            #print(fcoeff)
            #print(scoeff, scoeff.shape)
            #print(fcoeff, fcoeff.shape)
            convresult_all[i,:] = np.fft.irfft(scoeff * fcoeff, n=len(series[i,:]))/del_t
            #print(convresult_all[i,:])
        else:
            if i == 0:
                print("  apply analytic Fourier transform of 1/sqrt(t)")
            # Fourier domain convolution
            coeff = np.fft.rfft(series[i,:])*del_t
            T = del_t*series.shape[-1]  #Verified
            #print(del_t)
            #print(T)
            df = 1.0 / T
            IME = complex(0, 1)
            for j in range(len(coeff)):
                ifre = j
                f = ifre * df
                if f < df:
                    f = 0.1 * df
                coeff[j] *= np.sqrt(np.pi / 2) *  (1-IME) / np.sqrt(2 * np.pi * f)
            convresult_all[i,:] = np.fft.irfft(coeff, n=len(series[i,:]))/del_t
            
        convresult_all[i,:]*=scaling_factor[i]
    return convresult_all

def corrected_lisousi(series, model_param, nointeg_filter, filter_param_dict, taper_param={'taperlast':True, 'tapdel_s':0, 'tapslo_sm':0, 'tapsloset':False}, direct_wave=True, del_t = 1/1000, conv_opt='default', n_pad=1, for_verbose=False):

    filter_param_cl = filter_param(nointeg_filter, filter_param_dict)

    taperlast=taper_param['taperlast']
    tapdel_s=taper_param['tapdel_s']
    tapslo_sm=taper_param['tapslo_sm']
    tapsloset=taper_param['tapsloset']

    model_taper_param_cl = model_taper_param(direct_wave=direct_wave, del_t=del_t, model_param=model_param, n_pad=n_pad, #taperlast=True, tapdel_s=0, tapslo_sm=0, tapsloset=False
                                             taperlast=taperlast, tapdel_s=tapdel_s, tapslo_sm=tapslo_sm, tapsloset=tapsloset)

    if conv_opt !='time_domain':   #Padding only for frequency domains
        series = pad_series(series, n_pad, limitlength=True)
        
    if for_verbose:
        conv1, m1, taper, filt = point2line_source(series, filter_param_cl, model_taper_param_cl, conv_opt=conv_opt, for_verbose=for_verbose)
        return conv1, taper, filt
    else:
        conv1, m1 = point2line_source(series, filter_param_cl, model_taper_param_cl, conv_opt=conv_opt, for_verbose=for_verbose)
        return conv1
#print(conv1, m1)

def comparison(uncorrected_series, lisousi_to_folder, model_param, setting_list, n_pad=1, scaled=False):#, for_verbose=True):
    # for_verbose meaning for lisousi_verbose (prints values)
    file_name = setting_list[0]
    lis_data = raw_data(lisousi_to_folder, [file_name], trim_end_s=None)
    
    nointeg_filter=setting_list[1]
    filter_param_dict = setting_list[2]
    taper_param = setting_list[3]
    conv_opt = setting_list[4]
    
    man_lis_data, man_taper, man_filt = corrected_lisousi(uncorrected_series, model_param, nointeg_filter, filter_param_dict, taper_param, direct_wave=True, del_t = 1/1000, conv_opt=conv_opt, n_pad = n_pad, for_verbose=True)
    
    fig,axs = plt.subplots(1,1, figsize=[15,5])
    #series = lis_data.data_array-man_lis_data
    #scale_val=1
    #plots.plot_waveform_horizontal(axs, series[...,np.newaxis]*scale_val, sensor_distance=np.arange(0, 24*2, 1*2)+2, last_shape_dim=0, upto=-1, scale_val=1, log_fft=False, xlabel=False, ylabel=False, skip_index=[1])
    no_skip_list = [9]
    skip_index = [x for x in range(24) if x not in no_skip_list]

    scale_val = 0.2
    color = ['k', 'b']
    series = lis_data.data_array
    plots.plot_waveform_horizontal(axs, series[...,np.newaxis]*scale_val, sensor_distance=np.arange(0, 24*2, 1*2)+2,
                                   last_shape_dim=0, upto=-1, scale_val=1, log_fft=False, xlabel=False, ylabel=False, skip_index=skip_index, color=color[0])
    series = man_lis_data
    
    if scaled:
        scale = np.max(np.abs(lis_data.data_array))/np.max(np.abs(man_lis_data))
    else:
        scale = 1
    series*=scale
    print(f"man_lis_data scaled by {scale}")
    plots.plot_waveform_horizontal(axs, series[...,np.newaxis]*scale_val, sensor_distance=np.arange(0, 24*2, 1*2)+2,
                                   last_shape_dim=0, upto=-1, scale_val=1, log_fft=False, xlabel=True, ylabel=True, skip_index=skip_index, color=color[1])
    fig,axs = plt.subplots(1,1, figsize=[15,5])
    if lis_data.data_array.shape[-1]!=man_lis_data.shape[-1]:
        print(f"Corrected waveform shape is not same for manual {man_lis_data.shape[-1]} and ARC {lis_data.data_array.shape[-1]} calc, adjusted to {np.min([lis_data.data_array.shape[-1],man_lis_data.shape[-1]])}")
    
    idxx = np.min([lis_data.data_array.shape[-1],man_lis_data.shape[-1]])
    series = (lis_data.data_array[:,:idxx]-man_lis_data[:,:idxx])/np.max(np.abs(lis_data.data_array[:,:idxx]))
    print(np.max(np.abs(lis_data.data_array[:,:idxx]-man_lis_data[:,:idxx])), np.max(np.abs(lis_data.data_array[:,:idxx])))
    #print(np.max(np.abs(lis_data.data_array[:,:idxx]/np.max(np.abs(lis_data.data_array[:,:idxx]))-man_lis_data[:,:idxx]/np.max(np.abs(man_lis_data[:,:idxx])))), np.max(np.abs(lis_data.data_array[:,:idxx])))
    scale_val=1
    plots.plot_waveform_horizontal(axs, series[...,np.newaxis]*scale_val, sensor_distance=np.arange(0, 24*2, 1*2)+2,
                                   last_shape_dim=0, upto=-1, scale_val=1, log_fft=False, xlabel=True, ylabel=True, skip_index=skip_index, color=color[0])
    axs.set_xlim([0,50])
    return man_lis_data, man_taper, man_filt, lis_data.data_array
