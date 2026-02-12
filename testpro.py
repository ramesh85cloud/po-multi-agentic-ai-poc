from typing import List


def removeElement(nums: List[int], val: int) -> List[int]:
        result = []
        for i in range(len(nums)):
            if nums[i] != val:
                result = result + [nums[i]]
        return result
                
    

nums = [3,2,2,3]
val = 3
s = removeElement(nums, val)
print(s)