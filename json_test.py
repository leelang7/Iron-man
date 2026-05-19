import json
from pprint import pprint

with open('test.json', 'r') as json_file:
    parsed_data = json.load(json_file)

pprint(parsed_data)
print(type(parsed_data))