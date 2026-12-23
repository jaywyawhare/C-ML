#!/usr/bin/env python3
"""
Convolutional Neural Network Example

This example demonstrates:
- Building a CNN with convolutional and pooling layers
- Typical image processing architecture
- Training a CNN model
"""

import cml


def main():
    cml.init()
    cml.seed(42)

    print("Convolutional Neural Network Example\n")

    batch_size = 16
    num_classes = 10
    epochs = 10

    print("Creating synthetic image data...")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: 32x32x3 (height x width x channels)")
    print(f"  Number of classes: {num_classes}\n")

    X_train = cml.randn([batch_size, 3, 32, 32])
    y_train = cml.zeros([batch_size, num_classes])

    print("Building CNN model...")
    model = cml.Sequential()

    model.add(
        cml.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
    )
    model.add(cml.ReLU())
    model.add(cml.MaxPool2d(kernel_size=2, stride=2))

    model.add(
        cml.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
    )
    model.add(cml.ReLU())
    model.add(cml.MaxPool2d(kernel_size=2, stride=2))

    model.add(cml.Linear(64 * 8 * 8, 128))
    model.add(cml.ReLU())
    model.add(cml.Dropout(p=0.5))
    model.add(cml.Linear(128, num_classes))

    print(f"CNN model built with {len(model)} layers")

    optimizer = cml.Adam(model, lr=0.001)

    print(f"\nTraining for {epochs} epochs...\n")
    model.set_training(True)

    for epoch in range(epochs):
        optimizer.zero_grad()

        features = model(X_train)
        loss = cml.cross_entropy_loss(features, y_train)
        cml.backward(loss)
        optimizer.step()

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1:2d}/{epochs}: CNN training progress...")

    print("\nTraining complete!")

    print("\nRunning inference...")
    model.set_training(False)

    test_input = cml.randn([batch_size, 3, 32, 32])
    predictions = model(test_input)

    print(f"Inference complete!")
    print(f"Output predictions shape: {predictions.size} elements")

    cml.cleanup()
    print("\nDone!")


if __name__ == "__main__":
    main()
