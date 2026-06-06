from tensorflow.keras import backend as K

def precision_metric(y_true, y_pred):
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    pp = K.sum(K.round(K.clip(y_pred, 0, 1)))
    return tp / (pp + K.epsilon())

def recall_metric(y_true, y_pred):
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    ap = K.sum(K.round(K.clip(y_true, 0, 1)))
    return tp / (ap + K.epsilon())

def fscore_metric(y_true, y_pred):
    p = precision_metric(y_true, y_pred)
    r = recall_metric(y_true, y_pred)
    return 2 * (p * r) / (p + r + K.epsilon())

def get_custom_objects():
    return {
        'precision_metric': precision_metric,
        'recall_metric'   : recall_metric,
        'fscore_metric'   : fscore_metric,
    }
