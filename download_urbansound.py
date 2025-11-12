import soundata
import os

# Local dataset folder inside your project
data_dir = os.path.join(os.getcwd(), "dataset")

# Load dataset object with custom path
ds = soundata.initialize("urbansound8k", data_home=data_dir)

# Download UrbanSound8K to ./dataset
ds.download()
