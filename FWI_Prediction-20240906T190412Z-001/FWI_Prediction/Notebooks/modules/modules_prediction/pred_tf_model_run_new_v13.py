# COPY FUNCTIONS DIRECTLY FROM tf_model_run_new_v13, but only required for post-training

import tensorflow as tf

def r2(y, y_pred):
    residual = tf.reduce_sum(tf.square(tf.subtract(y, y_pred)))
    total = tf.reduce_sum(tf.square(tf.subtract(y, tf.reduce_mean(y))))
    r2 = tf.subtract(1.0, tf.divide(residual, total))
    return r2

def mean_absolute_error(y, y_pred):
    mae = tf.reduce_mean(tf.abs(tf.subtract(y, y_pred)))
    return mae

def mean_absolute_percentage_error(y, y_pred):
    mape = tf.reduce_mean(tf.abs(tf.divide(tf.subtract(y, y_pred), y))) * 100.0
    return mape

