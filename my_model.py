import onnxruntime as ort
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

class MyModel:
    def __init__(self, path = "model.onnx"):
        self.dict = {'antelope': 0, 'badger': 1, 'bat': 2, 'bear': 3, 'bee': 4, 'beetle': 5, 'bison': 6, 'boar': 7, 'butterfly': 8, 'cat': 9, 'caterpillar': 10, 'chimpanzee': 11, 'cockroach': 12, 'cow': 13, 'coyote': 14, 'crab': 15, 'crow': 16, 'deer': 17, 'dog': 18, 'dolphin': 19, 'donkey': 20, 'dragonfly': 21, 'duck': 22, 'eagle': 23, 'elephant': 24, 'flamingo': 25, 'fly': 26, 'fox': 27, 'goat': 28, 'goldfish': 29, 'goose': 30, 'gorilla': 31, 'grasshopper': 32, 'hamster': 33, 'hare': 34, 'hedgehog': 35, 'hippopotamus': 36, 'hornbill': 37, 'horse': 38, 'hummingbird': 39, 'hyena': 40, 'jellyfish': 41, 'kangaroo': 42, 'koala': 43, 'ladybugs': 44, 'leopard': 45, 'lion': 46, 'lizard': 47, 'lobster': 48, 'mosquito': 49, 'moth': 50, 'mouse': 51, 'octopus': 52, 'okapi': 53, 'orangutan': 54, 'otter': 55, 'owl': 56, 'ox': 57, 'oyster': 58, 'panda': 59, 'parrot': 60, 'pelecaniformes': 61, 'penguin': 62, 'pig': 63, 'pigeon': 64, 'porcupine': 65, 'possum': 66, 'raccoon': 67, 'rat': 68, 'reindeer': 69, 'rhinoceros': 70, 'sandpiper': 71, 'seahorse': 72, 'seal': 73, 'shark': 74, 'sheep': 75, 'snake': 76, 'sparrow': 77, 'squid': 78, 'squirrel': 79, 'starfish': 80, 'swan': 81, 'tiger': 82, 'turkey': 83, 'turtle': 84, 'whale': 85, 'wolf': 86, 'wombat': 87, 'woodpecker': 88, 'zebra': 89}
        self.idx_to_class = {idx: class_name for class_name, idx in self.dict.items()}
        self.session = ort.InferenceSession(path)
        input_details = self.session.get_inputs()
        self.input_name = input_details[0].name
        self.input_shape = input_details[0].shape

    def predict(self, path_to_input, full_probabilities=False):
            img = load_img(path_to_input, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) 
            img_array = img_array.astype(np.float32) / 255.0 
            outputs = self.session.run(None, {self.input_name: img_array})
            predictions = outputs[0]
            predicted_class_idx = np.argmax(predictions[0]) 
            predicted_probability = predictions[0][predicted_class_idx]
            predicted_class_name = self.idx_to_class[predicted_class_idx]

            if full_probabilities:
                result = {
                    "predicted_class": predicted_class_name,
                    "probability": predicted_probability,
                    "full_probabilities": {self.idx_to_class[i]: prob for i, prob in enumerate(predictions[0])}
                }
            else:
                result = {
                    "predicted_class": predicted_class_name,
                    "probability": predicted_probability,
                }
            return result