# Guide: Creating a `roboflow_datasets_info.json` File

The `roboflow_datasets_info.json` file is used to specify the datasets you want to download from Roboflow, along with your API key or access key. This file is typically required by scripts that automate dataset downloading and management.

## Step-by-Step Instructions

### 1. Gather Required Information

- **Roboflow API Key**: You can find this in your [Roboflow account settings](https://app.roboflow.com/settings/api).
- **Dataset Information**: For each dataset, you need:
  - The dataset's workspace name (organization or user)
  - The dataset's name
  - The version number you want to use

### 2. Create the JSON Structure

The file should be a JSON object with at least the following fields:

- `key`: Your Roboflow API key (as a string)
- `datasets`: A list of dataset objects, each with:
  - `workspace`: The workspace name
  - `dataset`: The dataset name
  - `version`: The version number (integer)


---

### Example JSON Structure


A template file is provided at `roboflow_datasets_info_template.json`. Simply copy this file, insert your API key into the `key` field, and save it as `roboflow_datasets_info.json`.
