import h5py
import json

path = r'output\stress_detection_cnn.h5'
try:
    with h5py.File(path, 'r+') as f:
        if 'model_config' in f.attrs:
            attr_val = f.attrs['model_config']
            if isinstance(attr_val, bytes):
                attr_val = attr_val.decode('utf-8')
            model_config = json.loads(attr_val)
            changed = False
            for layer in model_config.get('config', {}).get('layers', []):
                if 'config' in layer and 'batch_shape' in layer['config']:
                    layer['config']['batch_input_shape'] = layer['config'].pop('batch_shape')
                    changed = True
            
            if changed:
                f.attrs['model_config'] = json.dumps(model_config).encode('utf-8')
                print("Fixed model_config: changed batch_shape to batch_input_shape.")
            else:
                print("No batch_shape found to fix.")
except Exception as e:
    print(f"Error: {e}")
