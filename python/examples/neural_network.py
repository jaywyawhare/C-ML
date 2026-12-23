#!/usr/bin/env python3
"""
Neural Network Training - Build and train a simple neural network in Python

This example demonstrates:
- Building a neural network with Sequential
- Creating an optimizer
- Training loop with gradient descent
- Loss computation
"""

import cml


def main():
    cml.init()
    cml.seed(42)

    print("Neural Network Training Example\n")

    print("Creating sample data...")
    X = cml.randn([32, 10])
    y = cml.randn([32, 1])

    print("Building model...")
    model = cml.Sequential()
    model.add(cml.Linear(10, 20))
    model.add(cml.ReLU())
    model.add(cml.Linear(20, 10))
    model.add(cml.ReLU())
    model.add(cml.Linear(10, 1))

    print(f"Model has {len(model)} layers")

    print("Creating optimizer...")
    optimizer = cml.Adam(model, lr=0.001)

    model.set_training(True)

    print("\nTraining for 10 epochs...\n")
    for epoch in range(10):
        optimizer.zero_grad()
        output = model(X)
        loss = cml.mse_loss(output, y)
        cml.backward(loss)
        optimizer.step()

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1:2d}: Loss computed")

    print("\nTraining complete!")

    model.set_training(False)

    print("\nMaking predictions...")
    predictions = model(X)

    print(f"Predictions computed, shape: unknown (internal representation)")
    print(f"Number of predictions: {predictions.size}")

    cml.cleanup()
    print("\nDone!")


if __name__ == "__main__":
    main()
