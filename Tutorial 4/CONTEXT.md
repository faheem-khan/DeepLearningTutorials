# Tutorial 4 Context

## Topic
Image data augmentation with PyTorch.

## Relevant files
- `data_augment.py`: Main augmentation script.
- `test.jpeg`: Source image.
- `augmented_samples/`: Generated augmented JPEG files.
- `augmentation_preview.png`: Grid preview of generated samples.

## Implementation status
- Migrated the tutorial from TensorFlow/Keras to PyTorch.
- Removed the unnecessary neural-network and TensorFlow imports.
- Uses `torchvision.transforms` for resize, rotation, affine/shear/scale/translation, horizontal flip, brightness, contrast, and saturation.
- Generates 40 deterministic augmented images using a fixed random seed.
- Saves the samples and a 5×8 preview grid.

## Validation completed
- Recreated `.venv` from the available shared interpreter and installed PyTorch, torchvision, Pillow, and Matplotlib.
- Verified `torch 2.15.0+cpu` and `torchvision 0.29.2+cpu` imports.
- Ran `data_augment.py` successfully.
- Verified 40 images from `augmented_00.jpeg` through `augmented_39.jpeg`.
- Verified `augmentation_preview.png` contains a valid 5×8 preview grid.
- No Python syntax or editor errors remain in `data_augment.py`.
- Removed obsolete TensorFlow-style `augmented__*.jpeg` files.

## PDF completion
- Tutorial PDF: `Tutorial 4 Data Augumentation.pdf`.
- A single JPEG source image is used.
- Rotation, shear, zoom/scale, horizontal flip, brightness, contrast, and saturation are implemented.
- Exactly 40 augmented JPEG images are generated.
- A preview grid and saved-location output are provided.

## Assignment report
- Created an editable Word report: `Tutorial_4_Data_Augmentation_Report.docx`.
- Created a PDF report: `Tutorial_4_Data_Augmentation_Report.pdf`.
- The report includes objective, implementation, augmentation techniques, source image, code, generated preview, results, validation command, and conclusion.
- Both report files are ready for review and submission; the Word version can be customized before submission.
