"""ICAConvNet, adapted from Fan, Shi and Li (2021), "CNN-Based Personal Identification System Using Resting State EEG"."""
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, Reshape, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.optimizers import Adam


def build_icaconvnet(input_shape, num_classes, n_sources: int = 64):
    n_timesteps, n_channels = input_shape
    inp = Input(shape=(n_timesteps, n_channels))

    x = Dense(n_sources, use_bias=False, name='ica_projection')(inp)
    x = Reshape((n_timesteps, n_sources, 1))(x)

    x = Conv2D(32, kernel_size=(5, 3), strides=(2, 1), padding='same', activation='elu')(x)
    x = MaxPooling2D(pool_size=(2, 1), strides=(2, 1), padding='same')(x)

    x = Conv2D(32, kernel_size=(3, 3), strides=(1, 1), padding='same', activation='elu')(x)
    x = MaxPooling2D(pool_size=(1, 2), strides=(1, 2), padding='same')(x)

    x = Conv2D(32, kernel_size=(3, 3), strides=(1, 1), padding='same', activation='elu')(x)
    x = MaxPooling2D(pool_size=(2, 1), strides=(2, 1), padding='same')(x)

    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    out = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(learning_rate=3e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
