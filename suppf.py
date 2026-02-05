
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_datagens(SIZE):
    u_path = "/local_storage/users/hli0026/HU/5/animals/split_dataset"

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        u_path + '/train',	
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_test_datagen.flow_from_directory(
        u_path + '/val',
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=True
    )

    test_generator = val_test_datagen.flow_from_directory(
        u_path + '/test',
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator

def get_datagens_no_rescaling(SIZE):
    u_path = "/local_storage/users/hli0026/HU/5/animals/split_dataset"

    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_test_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow_from_directory(
        u_path + '/train',	
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_test_datagen.flow_from_directory(
        u_path + '/val',
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=True
    )

    test_generator = val_test_datagen.flow_from_directory(
        u_path + '/test',
        target_size=(SIZE, SIZE),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator