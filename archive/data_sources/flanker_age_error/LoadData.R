## Load data

library(doBy)
library(papaja)
library(stargazer, quietly = TRUE)
library(ggplot2)
library(gridExtra)
library(tidyr)
library(knitr)
library(kableExtra)
library(tinytex)
library(doBy)
library(brms)
library(dplyr)
library(tidybayes)
library(modelr)
library(rjson)
library(foreach)
library(lme4)
library(R.matlab)

#parameters for analyses
minRT <- 100 #screen out faster RTs

FlankerDat <- list()
StroopDat <- list()
SimonDat <- list()
  
  
########loading Stroop & Simons##########

#load and prep data
IgnoreThat1<-read.csv("2012_7/data/IgnoreThat_1.csv")
IgnoreThat2<-read.csv("2012_7/data/IgnoreThat_2.csv")
IgnoreThat3<-read.csv("2012_7/data/IgnoreThat_3.csv")
IgnoreThat4<-read.csv("2012_7/data/IgnoreThat_4.csv")

IgnoreThat<-rbind(IgnoreThat1,IgnoreThat2,IgnoreThat3,IgnoreThat4)

##There were *a lot* of subjects. So some happen to have the same RandomID
IgnoreThat <- IgnoreThat %>%
  mutate(randomID  = paste(as.character(randomID), as.character(startTime), as.character(sex), as.character(age), sep="")) %>%
  filter(practice == 0)

##Remove subjects who didn't finish
temp<-unique(IgnoreThat$randomID[IgnoreThat$trial==27 & IgnoreThat$part==2])
IgnoreThat <- IgnoreThat %>%
  filter(randomID %in% temp)

##Add demographics
demo <- IgnoreThat[IgnoreThat$trial==27 & IgnoreThat$part==2,] %>% dplyr::select(randomID,age,sex,normal_vision,English,Handed,Dyslexia,Disorder,Already,StartAge,PrimaryLang)
demo<-unique(demo)
IgnoreThat <- IgnoreThat %>% dplyr::select(-age,-sex,-normal_vision,-English,-Handed,-Dyslexia,-Disorder,-Already,-StartAge,-PrimaryLang) %>% merge(demo) 

##Remove subjects that don't speak English natively
IgnoreThat <- IgnoreThat %>% filter(English=="yes")

####occasionally the same response was recorded twice. remove those trials.
repeats<-summaryBy(RT~randomID+econdition+trial+word+wcolor+same+tarrow+tside+keypress,data=IgnoreThat,FUN=length,keep.names=TRUE)
temp <- summaryBy(RT~econdition,data=repeats[repeats$RT>1,], FUN=length, keep.names=TRUE)
StroopDat[["RepRes"]]<-temp$RT[temp$econdition=="col"]
SimonDat[["RepRes"]]<-temp$RT[temp$econdition=="arr"]
repeats<-repeats[repeats$RT==1,]
colnames(repeats)[length(colnames(repeats))]<-"keep"

##Remove subjects who don't have exactly the right number of trials in a particular experiment
trialspersub<-summaryBy(RT~randomID+econdition,data=IgnoreThat,FUN=length)
trialspersub$keep<-(trialspersub$RT.length==28)
temp<-summaryBy(keep~econdition,data=trialspersub[trialspersub$keep==FALSE,], FUN=length, keep.names=TRUE)
StroopDat[["WrongTrials"]]<-temp$keep[temp$econdition=="col"]
SimonDat[["WrongTrials"]]<-temp$keep[temp$econdition=="arr"]
IgnoreThat <- IgnoreThat %>% merge(trialspersub[trialspersub$keep==TRUE,c("randomID","econdition","keep")]) %>% dplyr::select(-keep)

StroopSim = list() #to hold exclusion numbers

#removing repeat subjects
StroopSim[["Already"]]<-length(levels(as.factor(as.character(IgnoreThat$randomID[IgnoreThat$Already=="yes"]))))
IgnoreThat <- IgnoreThat %>% filter(Already=="no")

#removing subjects with bad vision
StroopSim[["Vision"]]<-length(levels(as.factor(as.character(IgnoreThat$randomID[IgnoreThat$normal_vision=="yes"]))))
IgnoreThat <- IgnoreThat %>% filter(normal_vision=="no")

#removing subjects with a clinical disorder or Dyslexia
StroopSim[["Disorder"]]<-length(levels(as.factor(as.character(IgnoreThat$randomID[IgnoreThat$Dyslexia=="Yes" | IgnoreThat$Disorder=="Yes" ]))))
IgnoreThat <- IgnoreThat %>% filter(Dyslexia=="No" & Disorder=="No")

IgnoreThat <- IgnoreThat %>% rename(response = "keypress", id = "randomID") #rename for consistency with other tasks

#####load and prep Germine data##########
temp<-read.csv('GermineFlanker/Raw/hartshorne_flanker_data_06212021.csv')
#the syntax of the next line is brutal, but it doesn't seem to work otherwise
flanker<-foreach(i=c(1:dim(temp)[1]) , .combine="rbind", .inorder=FALSE) %do% 
  data.frame(matrix(unlist(fromJSON(temp$data[i])), nrow=length(fromJSON(temp$data[i])), byrow=T), 
             id=temp$id[i], 
             age=temp$age[i], 
             gender=temp$gender[i], 
             technical_problems=temp$technical_problems[i],
             native_language=temp$native_language[i],
             repeats=temp$repeats[i],
             trial=c(1:length(fromJSON(temp$data[i]))), 
             stringsAsFactors=FALSE)

colnames(flanker)<-c("type","targetType","flankerType","response","correct","RT","dwell","deadline","status","id","age","gender", "technical_problems","native_language","repeats","trial")
flanker<-flanker[flanker$type %in% c("test1","test2","test3"),]
#renumber trials. this is horrible code, but best I can think of.
for (i in levels(as.factor(flanker$id))){
    print(i)
    flanker$trial[flanker$id==i]<-c(0:(length(flanker$trial[flanker$id==i])-1))
}

flanker<-flanker[flanker$id!="1809557",] #one subject with duplicate data.
FlankerDat[["WrongTrials"]]<-1 #one such subject, curated by hand
repeated<-flanker[flanker$repeats==1,]
FlankerDat[["Already"]]<-length(levels(as.factor(as.character(repeated$id))))
flanker<-flanker[flanker$repeats!=1,]
tech<-flanker[flanker$technical_problems==1,]
FlankerDat[["Tech"]]<-length(levels(as.factor(as.character(tech$id))))
flanker<-flanker[flanker$technical_problems!=1,]
FlankerDat[["RepRes"]]<-0 #none of these (checked manually)
length(levels(as.factor(as.character(flanker$id))))

temp<-summaryBy(trial~id,data=flanker,FUN=min)
flanker <- flanker %>% merge(temp) %>% mutate(trial = trial - trial.min) %>% dplyr::select(-trial.min) #get the trial numbering right
flanker$response[flanker$response=="leftButton" | flanker$response=="x"]<-"left"
flanker$response[flanker$response=="rightButton" | flanker$response=="m"]<-"right"


#age filter
checkAges <- function(someDat){
  print("checkAges assumes first column is subjectID, second is age")
  someDat<-unique(someDat)
  colnames(someDat)<-c("ID","age")
  temp<-summaryBy(ID~age,data=someDat,FUN=length,keep.names=TRUE)
  minage=min(temp$age[temp$age>5 & temp$ID>=10])
  maxage=max(temp$age[temp$age>5 & temp$ID>=10])
  return(c(minage,maxage))
}

#how many removed by age filter?
countBadAges <- function(someDat, ages){
  print("countBadAges assumes first column is subjectID, second is age")
  someDat<-unique(someDat)
  colnames(someDat)<-c("ID","age")
  someDat <- someDat %>% group_by(age) %>% dplyr::summarise(count = n()) %>%
    filter(age < ages[1] | age > ages[2])
  return(sum(someDat$count))
}

SSages<-checkAges(IgnoreThat[,c("id","age")])
StroopSim[["Aged"]]<-countBadAges(IgnoreThat[,c("id","age")], SSages)

IgnoreThat <- IgnoreThat %>% filter(age >= SSages[1] & age <= SSages[2])

StroopSim[["Demo1"]] <- IgnoreThat %>% group_by(id,econdition) %>%
  dplyr::summarise(sex = min(sex), age = mean(age)) %>% 
  group_by(econdition) %>%
  dplyr::summarise(age.m = mean(age), N=n(), age.sd = sd(age))

StroopSim[["Demo2"]] <- IgnoreThat %>% group_by(id,econdition) %>%
  dplyr::summarise(sex = min(sex), age = mean(age)) %>% 
  group_by(econdition,sex) %>%
  dplyr::summarise(N = n())


Flankerages<-checkAges(flanker[,c("id","age")])
FlankerDat[["Aged"]]<-countBadAges(flanker[,c("id","age")], Flankerages)

flanker <- flanker %>% filter(age >= Flankerages[1] & age <= Flankerages[2])

FlankerDat[["Demo1"]] <- flanker %>% group_by(id) %>%
  dplyr::summarise(age = mean(age)) %>%
  dplyr::summarise(age.m = mean(age), age.sd = sd(age))

FlankerDat[["Demo2"]] <- flanker %>% group_by(id, gender) %>%
  dplyr::summarise(sex = min(gender)) %>%
  group_by(sex) %>%
  dplyr::summarise(N = n())

#import trial types
scoreTasks <- function(someData, trialFile){
  someData <- someData %>% merge(read.csv(trialFile)) %>%
    mutate(accuracy = (response==target))
  return(someData)
}

flanker <- scoreTasks(flanker, "flankerTrials.csv")
stroop <- scoreTasks(IgnoreThat[IgnoreThat$econdition=="col",], "Trials.csv")
simon <- scoreTasks(IgnoreThat[IgnoreThat$econdition=="arr",], "Trials.csv")

flanker<-flanker[!(flanker$trial %in% c(0,32,64)),]
stroop<-stroop[stroop$trial!=0,]
simon<-simon[simon$trial!=0,]

save(SSages, Flankerages, simon, stroop, flanker, StroopSim, StroopDat, SimonDat, FlankerDat, file="thedata_new")
