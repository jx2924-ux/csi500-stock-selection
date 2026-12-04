Reproduce my model's Training, validation, and testing results:
1. Download the training data: python download_data.py --start 20250101 --end 20260421
2. Run the python file Model_building.py

Reproduce my first porfolio for submission 1:
1. Update the data: python download_data.py --update --end 20260503
2. Run code file named Jinglin_Model_submission1.py
# Random state: The first submission cannot be reproduced exactly because one model component was trained without a fixed random seed. The current version fixes this issue by setting random_state=114514. Performance remains within normal numerical variation. I am very sorry for this mistake.

Reproduce my second porfolio for submission 2:
1. Update the data: python download_data.py --update --end 20260510
2. Run code file named Jinglin_Model_submission2.py
