# CS 542: Machine Learning
Optical Character Recognition  
Final Project  
SUNY Polytechnic Institute  
Fall 2026  
Michael Ballard, Deron Howe, Shazman Shahid  

## Description
This project experiments with training a character (A-Z, a-z) recognition model, using the EMNIST dataset. Different models are tested, but the main model is a 4 layer CNN.  

To run the code, use the *main.ipynb* notebook to train the different models and see training, validation, and test results. Then, after the models are saved, the 2 demo programs can be run. There is a bonus run on a different dataset (HEC from Kaggle) included at the end of the notebook, just as a fun experiment.  

There are already some saved models in the /models/ours/ directory from our own runs, which are used in the demo directly. To change the model used in the demo, simply change the directory loaded into the "checkpoint" variable near the top (NOTE: make sure the model variable above it is using the correct class depending on the saved model file loaded in: TestModel vs MinimalModel vs FCLModel). For user convenience, if a change is desired, the model lines and some directory lines are already included but commented out.  

Alternatively, *model_analysis.py* can be run separately, which trains and mass tests all the models, and then also outputs and saves training and validation results + plots, and test results + plot.  

The /models/ directory holds all the saved models. /models/ours/ is where are our own runs are saved, for reference. /models/new/ is where new models (your runs from *main.ipynb*) are saved. /models/analysis/ is where the runs and output results from the *models_analysis.py* are saved.

## Source Files
### main.ipynb          
Primary experimentation notebook  
Includes training, validation, and testing for Test, Minimal, FCL models from models.py
### models.py           
Definitions of final models  
**TestModel:** the main model with 4 convolutional layers and 3 fully connected layers  
**MinimalModel:** a very simple model with 1 convolutional layer and 2 fully connected layers  
**FCL:** a model consisting of only 4 fully connected layers (FCLs)
### old_models.py       
Definitions of obsolete models
### model_analysis.py   
Formatted tests for mass testing all models (run separately)
### simple_demo.py      
Single-character drawing demo
### big_demo.py         
Multi-character drawing demo with (non-ML) text-segmentation


## Setup and Usage

### Dependencies

Environement with Python >= 3.10 (conda or python venv)  
pytorch, torchvision : see [pytorch.org](https://pytorch.org/get-started/locally/) for the correct installation method given your hardware  
matplotlib : `python -m pip install matplotlib`  
kagglehub : `python -m pip install kagglehub`  

**Demo program only:**
tkinter : see [PyTutorial](https://pytutorial.com/how-to-install-tkinter-in-python/) for installation if needed, can check if already installed with `python -m tkinter`

### Usage

`main.ipynb` is the primary file used in this project for experimentation. It can be run as you would any other `.ipynb` file, just ensure you are using a kernel with the aforementioned dependencies met.  

`model_analysis.py` is for batch tests. It takes no parameters, and can be run with `python model_analysis.py`. The `model_list` variable is used for determining which models will be tested, with the entries in this list being of the format `(output_path:str, model_class:Class)`. The variables `old_model_list` and `new_model_list` are predefined lists containing the obsolete and current models respectively. 