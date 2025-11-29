ISSUES FOUND IN CLAUDE'S WORK: 
- The "copy paste" ready colab file didnt include the transformer model, only had CNN.
- The supposedly complete implementation of the CNN model used dummy data. 
- In the CNN file, the model weights were saved using a legacy function : "WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')"
- The documentation emphasized on training both models on parallel on Google Colab, while Colab does NOT support parallel running. Maybe it's different on the paid plan, but even if it is, it's an error.

Fixing the rest using Gemini code assist. Currently procrastinating actual code review.