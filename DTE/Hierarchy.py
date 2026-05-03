class Hierarchy:
    def __init__(self, df):
        """
        df: DataFrame with columns class_code1 ... class_codeN
        -1 means no class at that level.
        """
        self.df = df
        self.levels = df.shape[1]
        self.hierarchy = self._build_hierarchy()
        print(self.hierarchy)
    def _build_hierarchy(self):
        hierarchy = {}

        # For each level except the last
        for lvl in range(1, self.levels):
            parent_col = f"class_code{lvl}"
            child_col = f"class_code{lvl+1}"

            level_map = {}

            for parent, child in zip(self.df[parent_col], self.df[child_col]):
                if parent == -1 or child == -1:
                    continue

                parent = int(parent)
                child = int(child)

                if parent not in level_map:
                    level_map[parent] = set()

                level_map[parent].add(child)

            hierarchy[lvl] = level_map

        return hierarchy

    def get_hierarchy(self):
        return self.hierarchy
    
    def enforce_hierarchy(self, df):
        """
        df: DataFrame with columns class_code1 ... class_codeN
        Uses self.hierarchy to validate each row.
        Invalid child transitions are replaced with -1.
        """
        df = df.copy()
        levels = [f"class_code{i}" for i in range(1, self.levels + 1)]

        for idx, row in df.iterrows():

            for lvl in range(1, self.levels):
                parent = int(row[f"class_code{lvl}"])
                child = int(row[f"class_code{lvl+1}"])
                # print(row)                
                # print(parent)
                # print(child)
                # print(lvl)
                # print(self.hierarchy)
                # print(self.hierarchy[lvl])
                # print(self.hierarchy[lvl].keys())
                if child not in self.hierarchy[lvl].keys() :
                    # print(row)                
                    # print(parent)
                    # print(child)
                    # print(lvl)
                    # print(self.hierarchy)
                    # print(self.hierarchy[lvl])
                    # print(self.hierarchy[lvl].keys())                
                    for deeper in range(lvl+1, self.levels):
                        # print(row)
                        # print(deeper)
                        df.at[idx, f"class_code{deeper+1}"] = -1
                        # print(row)
                        # print("-0-------")
                    #print(row)
                    break

        return df
