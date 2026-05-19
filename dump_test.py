import json

data = {'name' : 'abc', 'age' : 25}

with open('./dump_test.json', 'w') as f:
    json.dump(data, f)