# detector/models.py
from django.db import models

class Camera(models.Model):
    name = models.CharField(max_length=100)
    source = models.CharField(max_length=255) # Can be '0', '1', or RTSP URL
        is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.source})"

class IntrusionLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    image = models.ImageField(upload_to='intrusions/')
    details = models.CharField(max_length=255, default='Intruder Detected')
    camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True, blank=True)

    def __str__(self):
        return f"Intrusion at {self.timestamp}"

class Person(models.Model):
    name = models.CharField(max_length=100)
    relationship = models.CharField(max_length=50, default='Unknown')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.relationship})"

class PersonPhoto(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='photos')
    image = models.ImageField(upload_to='known_faces/')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Photo for {self.person.name}"

class SystemSettings(models.Model):
    is_armed = models.BooleanField(default=True)
    alerts_enabled = models.BooleanField(default=True)
    sensitivity = models.IntegerField(default=50) # 1-100 scale
    primary_phone = models.CharField(max_length=20, default='+1234567890')
    secondary_phone = models.CharField(max_length=20, default='', blank=True)
    active_camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True, blank=True)
    anonymous_timer = models.IntegerField(default=5) # Seconds before triggering alarm
    
    
    class Meta:
        verbose_name_plural = "System Settings"

    def __str__(self):
        return "Global System Settings"

    @classmethod
    def get_settings(cls):
        obj, created = cls.objects.get_or_create(id=1)
        return obj
