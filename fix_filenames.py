"""Quick fix script for filename spaces"""

import os

# Read the file
with open('Complete_Data_Mining_Project.py', 'r') as f:
    content = f.read()

# Replace all spaces before . png
content = content.replace('. png', '.png')

# Write back
with open('Complete_Data_Mining_Project.py', 'w') as f:
    f.write(content)

print("✓ All filename spaces fixed!")
print("Now run: python Complete_Data_Mining_Project.py")