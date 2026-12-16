# Phase 08: supervised fine-tuning

SFT must mask prompt tokens and train only response targets when response
loss is used. Every run compares against the preserved pretrained checkpoint.

No SFT checkpoint can be marked deployable solely because test loss improves.
