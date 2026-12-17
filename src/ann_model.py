
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam, RMSprop


def build_ann(
    input_dim,
    neurons=64,
    dropout_rate=0.30,
    hidden_layers=1,
    learning_rate=0.001,
    optimizer="adam"
):
    model = Sequential(name="ANN")

    model.add(Input(shape=(input_dim,)))

    for _ in range(hidden_layers):
        model.add(
            Dense(
                neurons,
                activation="relu",
                kernel_regularizer=l2(0.001)
            )
        )

        model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation="sigmoid"))

    if optimizer.lower() == "adam":
        selected_optimizer = Adam(learning_rate=learning_rate)

    elif optimizer.lower() == "rmsprop":
        selected_optimizer = RMSprop(learning_rate=learning_rate)

    else:
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    model.compile(
        optimizer=selected_optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", "AUC"]
    )

    return model
