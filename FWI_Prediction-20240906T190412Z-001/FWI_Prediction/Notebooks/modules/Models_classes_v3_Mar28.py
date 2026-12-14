# Preparing for 100k data
import tensorflow as tf
from tensorflow.keras.layers import Layer

class scaing_tf(Layer):
    def __init__(self, fft_scale, **kwargs):
        super(MyLayer, self).__init__(**kwargs)
        self.fft_scale = fft_scale
        
    def call(self, x):
        return tf.math.scalar_mul(self.fft_scale, input_2)

class multiple_input_2Dense_BatchNorm():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', rate=0.4, **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name='multiple_input_2Dense'
        self.addn_info = addn_info
        
        self.rate = rate #dropout rate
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
        x_1 = tf.keras.layers.BatchNormalization(axis=3)(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.BatchNormalization(axis=3)(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_1)
        x_1 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_1)
        x_1 = tf.keras.layers.BatchNormalization(axis=3)(x_1)
        x_1 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_1)  #Either 3,3 or 1,3:: similar to x_2

        x_2 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_2)
        x_2 = tf.keras.layers.BatchNormalization(axis=3)(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.BatchNormalization(axis=3)(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_2)
        x_2 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_2)
        x_2 = tf.keras.layers.BatchNormalization(axis=3)(x_2)
        x_2 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_2)
        
        if self.input_3_opt:
            x_3 = tf.keras.layers.Conv2D(int(32*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(input_3)
            x_3 = tf.keras.layers.BatchNormalization(axis=3)(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(64*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.BatchNormalization(axis=3)(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(1, 3))(x_3)
            x_3 = tf.keras.layers.Conv2D(int(128*self.coeff), kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(x_3)
            x_3 = tf.keras.layers.BatchNormalization(axis=3)(x_3)
            x_3 = tf.keras.layers.MaxPooling2D(pool_size=(3, 3))(x_3)  #Either 3,3 or 1,3:: similar to x_2

        # Merge the branches (you can use different merge techniques depending on your problem)
        if self.input_3_opt:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2, x_3])
        else:
            merged = tf.keras.layers.Concatenate(axis=-1)([x_1, x_2])

        # Additional layers to process the merged feature map
        #x = tf.keras.layers.Flatten()(merged)
        x = tf.keras.layers.Conv2D(512*self.coeff_2, kernel_size=[1,3], activation="relu", kernel_initializer='he_uniform')(merged)  #Use square from here
        x = tf.keras.layers.BatchNormalization(axis=3)(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = tf.keras.layers.Conv2D(1024*self.coeff_2, kernel_size=[3,3], activation="relu", kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.BatchNormalization(axis=3)(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(self.rate)(x)
        x = tf.keras.layers.Dense(500*self.coeff_2, activation='relu', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Dropout(self.rate)(x)
        x = tf.keras.layers.Dense(int(self.output_shape[0]*self.output_shape[1]), activation='linear', kernel_initializer='he_uniform')(x)
        x = tf.keras.layers.Reshape(self.output_shape)(x)

        model = tf.keras.Model(inputs=input_single, outputs=x)
        return model

class multiple_input_22_inputs_norm():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name=kwargs.get('name', 'multiple_input_22_inputs_norm')
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        self.fft_scale = kwargs.get('fft_scale', 1.0)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, fft_scale={self.fft_scale}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
              # Split the input into two separate branches
        input_1 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, :1], x[:, 13:, :, :1]], axis=1))(input_single)
        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:2], x[:, 13:, :, 1:2]], axis=1))(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 2:3], x[:, 13:, :, 2:3]], axis=1))(input_single)

            input_2 = scaing_tf(self.fft_scale)(input_2)

            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            #input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
        else:
            input_2 = tf.keras.layers.Lambda(lambda x: tf.concat([x[:, :11, :, 1:3], x[:, 13:, :, 1:3]], axis=1))(input_single)
            #input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:3])(input_single)
            

        #Normalize the first layer individually on each recievers channel:
        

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
    
class multiple_input_24_inputs_norm():
    def __init__(self, input_shape=(24,1000,3), output_shape=(80,200), addn_info="", fft_option='abs_angle', **kwargs):
        self.input_shape=input_shape
        self.output_shape=output_shape
        self.name=kwargs.get('name', 'multiple_input_24_inputs_norm')
        self.addn_info = addn_info
        
        self.coeff = kwargs.get('coeff', 1)
        self.coeff_2 = kwargs.get('coeff_2', 1)
        self.input_3_opt = kwargs.get('input_3_opt', False)
        self.fft_scale = kwargs.get('fft_scale', 1.0)
        
        self.params=f'coeff={self.coeff}, coeff_2={self.coeff_2}, input_3_opt={self.input_3_opt}, fft_scale={self.fft_scale}, input_shape={input_shape}, output_shape={output_shape}'
        self.fft_option=fft_option
        
    def model(self):
        input_single = tf.keras.Input(shape=self.input_shape)
    
        # Split the input into two separate branches
        input_1 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 0:1])(input_single)

        if self.input_3_opt:
            input_2 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 1:2])(input_single)
            input_3 = tf.keras.layers.Lambda(lambda x: x[:, :, :, 2:3])(input_single)
            input_2 = tf.math.scalar_mul(self.fft_scale, input_2)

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
    
