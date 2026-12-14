# Preparing for 100k data
import tensorflow as tf

class multiple_input_2Dense():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_2Dense'
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        input_1 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 0:1])(input_single)

        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)

        x_1 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_1)  #Either 3,3 or 1,3:: similar to x_2

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)

        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model

class vantassel_et_al_2022():
    def __init__(self, input_shape=(24,1000,1), output_shape=(80,200), addn_info="", fft_option='none'):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='vantassel_et_al_2022'
        self.params=f'input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        self.addn_info = addn_info
        
    def model(self):
        inputs = tf.keras.Input(shape=self.input_shape)
        x = tf.keras.layers.Conv2D(32, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(inputs)
        #x = tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x)
        x = tf.keras.layers.Conv2D(32, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x)
        x = tf.keras.layers.Conv2D(64, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 3))(x)
        x = tf.keras.layers.Conv2D(128, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(128, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)
        return tf.keras.Model(inputs, x)
    

class multiple_input_freq_domain():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_freq_domain'
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        #input_1 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 0:1])(input_single)

        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)

        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model

class multiple_input_22_inputs():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_22_inputs'
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        input_1 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, :1], x[:, 13:, :, :1]], axis=1))(input_single)
        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:2], x[:, 13:, :, 1:2]], axis=1))(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 2:3], x[:, 13:, :, 2:3]], axis=1))(input_single)

            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            #input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:3], x[:, 13:, :, 1:3]], axis=1))(input_single)
            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)

        x_1 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_1)  #Either 3,3 or 1,3:: similar to x_2

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)

        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model
    
class multiple_input_22_inputs_unequal_fft_size():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_22_inputs_unequal_fft_size'
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        self.rfft_n = kwargs.get('rfft_n', [0,1000])
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        input_1 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, :1], x[:, 13:, :, :1]], axis=1))(input_single)
        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, self.rfft_n[0]:self.rfft_n[1], 1:2], x[:, 13:, self.rfft_n[0]:self.rfft_n[1], 1:2]], axis=1))(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, self.rfft_n[0]:self.rfft_n[1], 2:3], x[:, 13:, self.rfft_n[0]:self.rfft_n[1], 2:3]], axis=1))(input_single)

            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            #input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:3], x[:, 13:, :, 1:3]], axis=1))(input_single)
            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)

        x_1 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], strides = [1,2], activation="relu", kernel_initializer='he_uniform')(input_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_1)  #Either 3,3 or 1,3:: similar to x_2

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)

        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model
    
class multiple_input_22_inputs_freq():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_22_inputs_freq'
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:2], x[:, 13:, :, 1:2]], axis=1))(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 2:3], x[:, 13:, :, 2:3]], axis=1))(input_single)

            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            #input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:3], x[:, 13:, :, 1:3]], axis=1))(input_single)
            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)

        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model

