#[derive(Debug)]
pub struct BoundedArena<T> {
    slots: Vec<Option<Vec<T>>>,
    capacity: usize,
}

impl<T> BoundedArena<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            capacity,
        }
    }
    pub fn allocate(&mut self, value: Vec<T>) -> Result<usize, &'static str> {
        if let Some((i, slot)) = self.slots.iter_mut().enumerate().find(|(_, s)| s.is_none()) {
            *slot = Some(value);
            return Ok(i);
        }
        if self.slots.len() == self.capacity {
            return Err("arena capacity exceeded");
        }
        self.slots.push(Some(value));
        Ok(self.slots.len() - 1)
    }
    pub fn release(&mut self, index: usize) -> Option<Vec<T>> {
        self.slots.get_mut(index)?.take()
    }
    pub fn get(&self, index: usize) -> Option<&[T]> {
        self.slots.get(index)?.as_deref()
    }
    pub fn get_mut(&mut self, index: usize) -> Option<&mut [T]> {
        self.slots.get_mut(index)?.as_deref_mut()
    }
    pub fn used(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}
