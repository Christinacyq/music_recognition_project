

def create_log(self, log_name: str, key_name: str, *value_names):
    """
    Create a csv for logging information
    :param log_name: The name of the log. The log filename will be <log_name>.csv.
    :param key_name: The name of the attribute that is used as key (e.g. epoch number)
    :param value_names: The names of the attributes that are logged
    """
    if log_name in self._logs.keys():
        raise Exception('Log already exists!')
    # Add to existing logs
    self._logs[log_name] = (key_name, value_names)
    # Create log file. Create columns
    with open(self.log_dir + f'/{log_name}.csv', 'w') as f:
        f.write(','.join((key_name,) + value_names) + '\n')